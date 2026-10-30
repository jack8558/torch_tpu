# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU TPU-interpret sweeps over DMA schedules, seeds, and NaN-poisoned memory.

`verify_with_cpu_interpret` executes a TorchTPU `@jax_op` or a raw JAX function
on CPU virtual devices under `pltpu.force_tpu_interpret_mode` across multiple
`(DmaScheduleMode, seed)` schedules:

* Checks the interpreter's internal `pltpu.races` tracker after each schedule
  for dynamically observed data races (`DATA_RACE`) and non-zero semaphore exits
  (`SEMAPHORE_NONZERO_EXIT`).
* Runs with `uninitialized_memory="nan"` and, whenever a NaN appears in an
  output tensor, re-runs with `uninitialized_memory="zero"` on the same schedule
  so genuine uninitialized VMEM reads (`NAN_OR_UNINIT_READ`) are distinguished
  from intentional kernel-computed NaNs (such as causal attention masks or
  out-of-domain math).
* Compares output tensors across all `(DmaScheduleMode, seed)` combinations to
  detect schedule-dependent non-determinism (`SCHEDULE_DIVERGENCE`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import inspect
from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import torch
from torch_tpu._internal.pallas.verify import findings
from torch_tpu._internal.pallas.verify import fx_verifier

_INTERPRET = findings.Phase.INTERPRET

InterpretSweepConfig = findings.InterpretSweepConfig


def make_interpret_params(**params: Any) -> pltpu.InterpretParams:
  """Builds `pltpu.InterpretParams`, dropping fields this JAX lacks.

  For example `on_race` only exists in newer JAX releases; without it races
  are still recorded and checked after the run.

  Args:
    **params: `pltpu.InterpretParams` fields.

  Returns:
    The interpret parameters.
  """
  supported = {f.name for f in dataclasses.fields(pltpu.InterpretParams)}
  return pltpu.InterpretParams(
      **{k: v for k, v in params.items() if k in supported}
  )


# The CPU interpreter of older JAX releases (0.9 for example) fails on DMAs and
# semaphore signals between devices and then fails every later interpret run
# in the process, so kernels with such operations only run on newer releases.
_MIN_JAX_FOR_REMOTE_INTERPRET = (0, 11, 2)


def remote_interpret_supported() -> bool:
  """Returns whether this JAX can interpret operations between devices."""
  return tuple(jax.__version_info__[:3]) >= _MIN_JAX_FOR_REMOTE_INTERPRET


def _tensor_has_nan(tensor: torch.Tensor) -> bool:
  if not tensor.is_floating_point():
    return False
  if tensor.dtype in fx_verifier.FLOAT8_TORCH_DTYPES:
    return bool(
        torch.isnan(tensor.detach().cpu().to(torch.float32)).any().item()
    )
  return bool(torch.isnan(tensor).any().item())


def _prepare_jax_arg_on_cpu(
    val: jax.Array | jax.ShapeDtypeStruct,
    cpu0: jax.Device,
    cpu_mesh: jax.sharding.Mesh | None,
    *,
    seed: int,
) -> jax.Array:
  arr = _uncommitted_cpu_array(val, cpu0, seed=seed)
  sharding = getattr(val, "sharding", None)
  if isinstance(sharding, jax.sharding.NamedSharding) and cpu_mesh is not None:
    return jax.device_put(
        arr, jax.sharding.NamedSharding(cpu_mesh, sharding.spec)
    )
  return arr


def _prepare_cpu_inputs(
    op_or_fn: Any,
    example_args: Sequence[Any],
    example_kwargs: Mapping[str, Any],
) -> tuple[
    Any,
    list[Any],
    dict[str, Any],
    jax.sharding.Mesh | None,
    bool,
]:
  """Prepares `(raw_fn, jax_args, jax_kwargs, cpu_mesh, input_had_nan)`."""
  jax_callable = fx_verifier.extract_jax_callable(op_or_fn)
  has_named_sharding = jax_callable is not None or any(
      isinstance(getattr(leaf, "sharding", None), jax.sharding.NamedSharding)
      for leaf in jax.tree.leaves((tuple(example_args), dict(example_kwargs)))
  )
  raw_fn, mesh_or_cpu_mesh = fx_verifier.unwrap_raw_jax_fn(
      op_or_fn,
      prefer_cpu_mesh=True,
      preserve_axis_types=has_named_sharding,
  )

  if mesh_or_cpu_mesh is not None and fx_verifier.is_mock_tpu_mesh(
      mesh_or_cpu_mesh
  ):
    num = mesh_or_cpu_mesh.size
    raise ValueError(
        f"the {num}-device mesh needs {num} virtual CPU devices but only"
        f" {len(jax.devices('cpu'))} exist; before JAX initializes, set"
        f" XLA_FLAGS=--xla_force_host_platform_device_count={num} or call"
        f' jax.config.update("jax_num_cpu_devices", {num})'
    )
  cpu_mesh: jax.sharding.Mesh | None = mesh_or_cpu_mesh  # type: ignore[assignment]

  if jax_callable is not None:
    # pylint: disable=protected-access
    norm_args, norm_kwargs = jax_callable._normalize_invocation_args(
        example_args, dict(example_kwargs)
    )
    # pylint: enable=protected-access
    norm_args = fx_verifier.replace_mock_meshes_in_pytree(norm_args, cpu_mesh)
    norm_kwargs = fx_verifier.replace_mock_meshes_in_pytree(
        norm_kwargs, cpu_mesh
    )
    in_specs = jax_callable.input_partition_specs
  else:
    norm_args = fx_verifier.replace_mock_meshes_in_pytree(
        list(example_args), cpu_mesh
    )
    norm_kwargs = fx_verifier.replace_mock_meshes_in_pytree(
        dict(example_kwargs), cpu_mesh
    )
    in_specs = None

  cpu0 = jax.devices("cpu")[0]
  input_had_nan = False
  seed_counter = 0

  def _convert_tree(val: Any, spec: Any) -> Any:
    nonlocal input_had_nan, seed_counter
    if isinstance(val, torch.Tensor):
      if _tensor_has_nan(val):
        input_had_nan = True
      if cpu_mesh is not None:
        return fx_verifier.build_sharded_cpu_array(
            val, cpu_mesh, spec, distinguish_ranks=True
        )
      np_val, jax_dtype = fx_verifier.tensor_to_numpy(val)
      return jax.device_put(jnp.asarray(np_val, dtype=jax_dtype), cpu0)
    if isinstance(val, (jax.Array, jax.ShapeDtypeStruct)):
      if isinstance(val, jax.Array):
        if jnp.issubdtype(val.dtype, jnp.floating) and bool(
            jnp.isnan(val.astype(jnp.float32)).any()
        ):
          input_had_nan = True
      cur_seed = seed_counter
      seed_counter += 1
      return _prepare_jax_arg_on_cpu(val, cpu0, cpu_mesh, seed=cur_seed)
    if isinstance(val, (tuple, list)):
      return type(val)(
          _convert_tree(
              elem,
              spec[j]
              if isinstance(spec, (tuple, list))
              and not isinstance(spec, jax.sharding.PartitionSpec)
              and j < len(spec)
              else spec,
          )
          for j, elem in enumerate(val)
      )
    if isinstance(val, Mapping):
      return {
          k: _convert_tree(
              v, spec.get(k) if isinstance(spec, Mapping) else spec
          )
          for k, v in val.items()
      }
    return val

  jax_args: list[Any] = []
  with fx_verifier.cpu_interpret_mesh_context(cpu_mesh):
    for i, arg in enumerate(norm_args):
      if jax_callable is not None and fx_verifier.is_static_positional_arg(
          jax_callable, i
      ):
        jax_args.append(arg)
        continue
      spec = in_specs[i] if in_specs is not None and i < len(in_specs) else None
      jax_args.append(_convert_tree(arg, spec))

    jax_kwargs: dict[str, Any] = {
        k: _convert_tree(val, None) for k, val in norm_kwargs.items()
    }

  return raw_fn, jax_args, jax_kwargs, cpu_mesh, input_had_nan


def _uncommitted_cpu_array(
    value: jax.Array | jax.ShapeDtypeStruct, cpu0: jax.Device, *, seed: int
) -> jax.Array:
  """Returns `value`, or example values for its shape, on the host CPU.

  The array is uncommitted, so that `jax.jit` and `jax.shard_map` in the
  function under test may place it on any CPU devices.

  Args:
    value: A concrete array, or an abstract argument to fill with deterministic
      example values.
    cpu0: The CPU device to create the array on.
    seed: Seed of the example values.

  Returns:
    The array.
  """
  if isinstance(value, jax.Array):
    host_value = np.asarray(value)
  else:
    rng = np.random.default_rng(seed)
    if jnp.issubdtype(value.dtype, jnp.floating):
      # Positive values keep functions like log and sqrt finite.
      host_value = rng.uniform(0.5, 1.5, value.shape)
    elif jnp.issubdtype(value.dtype, jnp.bool_):
      host_value = rng.integers(0, 2, value.shape).astype(np.bool_)
    else:
      host_value = rng.integers(0, 8, value.shape)
  with jax.default_device(cpu0):
    return jnp.asarray(host_value, dtype=value.dtype)


def _classify_interpret_exception(
    exc: Exception,
    op_name: str,
    schedule_desc: str,
) -> findings.VerificationFinding:
  """Maps a CPU TPU interpret exception onto a structured `VerificationFinding`.

  Exceptions that do not name a kernel bug may come from features that the
  interpreter of the installed JAX does not support (for example, JAX 0.9
  fails multi-device remote DMAs with a KeyError), so they are reported as
  incomplete verification rather than as errors.

  Args:
    exc: The exception raised by the interpret run.
    op_name: Name of the op in findings.
    schedule_desc: Description of the schedule that was run.

  Returns:
    The finding.
  """
  msg = str(exc).strip()
  lower = msg.lower()
  if "race detected" in lower:
    cat = findings.FindingCategory.DATA_RACE
  elif "out of bounds" in lower or "out-of-bounds" in lower:
    cat = findings.FindingCategory.OUT_OF_BOUNDS_ACCESS
  elif "semaphore" in lower and (
      "non-zero" in lower
      or "nonzero" in lower
      or "exit" in lower
      or "!= 0" in lower
  ):
    cat = findings.FindingCategory.SEMAPHORE_NONZERO_EXIT
  elif "revisited block" in lower or "revisiting block" in lower:
    cat = findings.FindingCategory.HARDWARE_CONSTRAINT_VIOLATION
  else:
    # Interpreter failures inside callbacks end with the original traceback.
    last_line = msg.splitlines()[-1] if msg else ""
    return findings.VerificationFinding(
        category=findings.FindingCategory.VERIFICATION_INCOMPLETE,
        severity=findings.Severity.WARNING,
        phase=_INTERPRET,
        op_name=op_name,
        message=(
            "skipped CPU interpret runs because the interpreter raised"
            f" ({schedule_desc}) {type(exc).__name__}: {last_line}; the kernel"
            " may be invalid or use features that the interpreter of this JAX"
            " version does not support"
        ),
    )
  return findings.VerificationFinding(
      category=cat,
      severity=findings.Severity.ERROR,
      phase=_INTERPRET,
      op_name=op_name,
      message=f"CPU TPU interpret ({schedule_desc}) raised: {msg}",
  )


def _interpret_run(
    raw_fn: Any,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    params: pltpu.InterpretParams,
    cpu_device: jax.Device | None,
    cpu_mesh: jax.sharding.Mesh | None = None,
) -> tuple[list[np.ndarray], bool]:
  """Runs `raw_fn` once in TPU interpret mode.

  Args:
    raw_fn: The JAX function to run.
    args: Positional arguments.
    kwargs: Keyword arguments.
    params: Interpret-mode parameters.
    cpu_device: Default device for single-device functions; None for functions
      that place their inputs on a CPU mesh themselves.
    cpu_mesh: Concrete CPU mesh when running multi-device kernels.

  Returns:
    The array outputs as NumPy arrays, and whether the race detector fired.
  """
  pltpu.reset_tpu_interpret_mode_state()
  dev_ctx = (
      contextlib.nullcontext()
      if cpu_device is None
      else jax.default_device(cpu_device)
  )
  mesh_ctx = fx_verifier.cpu_interpret_mesh_context(cpu_mesh)
  try:
    with mesh_ctx, dev_ctx, pltpu.force_tpu_interpret_mode(params):
      # Copy array inputs so that kernels that write their inputs do not affect
      # later runs.
      run_args = jax.tree.map(
          lambda a: jnp.copy(a) if isinstance(a, jax.Array) else a, list(args)
      )
      run_kwargs = jax.tree.map(
          lambda v: jnp.copy(v) if isinstance(v, jax.Array) else v, dict(kwargs)
      )
      out = raw_fn(*run_args, **run_kwargs)
      leaves = [
          np.asarray(leaf.astype(jnp.float32))
          if jnp.issubdtype(leaf.dtype, jnp.floating)
          and not np.issubdtype(leaf.dtype, np.floating)
          else np.asarray(leaf)
          for leaf in jax.tree.leaves(out)
          if isinstance(leaf, jax.Array)
      ]
      jax.effects_barrier()
      interpret_mod = inspect.getmodule(pltpu.reset_tpu_interpret_mode_state)
      races_state = getattr(interpret_mod, "races", None)
      race_found = races_state is not None and bool(races_state.races_found)
    return leaves, race_found
  finally:
    pltpu.reset_tpu_interpret_mode_state()


def _uninitialized_memory_message(
    leaves: Sequence[np.ndarray], control: Sequence[np.ndarray]
) -> str | None:
  """Describes output elements of `leaves` that zero-filled `control` avoids."""
  for out_idx, (arr, ctrl) in enumerate(zip(leaves, control)):
    if arr.shape != ctrl.shape:
      continue
    if np.issubdtype(arr.dtype, np.floating):
      extra = np.isnan(arr) & ~np.isnan(ctrl)
      if extra.any():
        return (
            f"output[{out_idx}] contains {int(extra.sum())}/{arr.size} NaN"
            " value(s) that disappear when uninitialized memory is zero-filled,"
            " so the kernel reads uninitialized VMEM or unmasked padding"
        )
    else:
      diff = arr != ctrl
      if diff.any():
        return (
            f"output[{out_idx}] has {int(diff.sum())}/{arr.size} element(s)"
            " that change when uninitialized memory is zero-filled instead of"
            " poisoned, so the kernel reads uninitialized VMEM or unmasked"
            " padding"
        )
  return None


def verify_with_cpu_interpret(
    op_or_fn: Any,
    example_args: Sequence[Any],
    example_kwargs: Mapping[str, Any] | None = None,
    *,
    config: InterpretSweepConfig = InterpretSweepConfig(),
) -> findings.VerificationReport:
  """Sweeps a single-chip or distributed Pallas op on CPU TPU interpret mode."""
  kwargs = dict(example_kwargs or {})
  op_name = fx_verifier.get_op_display_name(op_or_fn)
  detected: list[findings.VerificationFinding] = []

  try:
    raw_fn, base_args, base_kwargs, cpu_mesh, input_had_nan = (
        _prepare_cpu_inputs(op_or_fn, example_args, kwargs)
    )
  except (ValueError, TypeError, NotImplementedError) as exc:
    detected.append(
        findings.VerificationFinding(
            category=findings.FindingCategory.VERIFICATION_INCOMPLETE,
            severity=findings.Severity.WARNING,
            phase=_INTERPRET,
            op_name=op_name,
            message=f"skipped CPU interpret runs: {exc}",
        )
    )
    return findings.report_of(_INTERPRET, detected)

  cpu_device = None if cpu_mesh is not None else jax.devices("cpu")[0]
  poison_uninitialized = (
      config.uninitialized_memory is findings.UninitMemoryMode.NAN
  )
  baseline_schedule: str | None = None
  baseline_leaves: list[np.ndarray] | None = None
  reported_race = False
  reported_exc_categories: set[findings.FindingCategory] = set()
  reported_nan = input_had_nan or not poison_uninitialized
  checked_non_float_uninit = False
  reported_divergence = False

  for mode in config.schedule_modes:
    for seed in config.seeds:
      schedule_desc = f"dma={mode.value}, seed={seed}"
      schedule_params = dict(
          dma_execution_mode=(
              "eager" if mode is findings.DmaScheduleMode.EAGER else "on_wait"
          ),
          detect_races=True,
          on_race="raise",
          out_of_bounds_reads="raise",
          random_seed=seed,
      )
      params = make_interpret_params(
          uninitialized_memory=config.uninitialized_memory.value,
          **schedule_params,
      )
      try:
        np_leaves, race_found = _interpret_run(
            raw_fn, base_args, base_kwargs, params, cpu_device, cpu_mesh
        )
      except Exception as exc:  # pylint: disable=broad-exception-caught
        finding = _classify_interpret_exception(exc, op_name, schedule_desc)
        if finding.category is findings.FindingCategory.VERIFICATION_INCOMPLETE:
          # Every other schedule would fail the same way.
          return findings.report_of(_INTERPRET, (*detected, finding))
        if finding.category is findings.FindingCategory.DATA_RACE:
          if not reported_race:
            reported_race = True
            detected.append(finding)
          # Re-run without `detect_races` so uninitialized-memory and
          # schedule-divergence checks still inspect this schedule's outputs.
          try:
            np_leaves, _ = _interpret_run(
                raw_fn,
                base_args,
                base_kwargs,
                make_interpret_params(
                    uninitialized_memory=config.uninitialized_memory.value,
                    **{**schedule_params, "detect_races": False},
                ),
                cpu_device,
                cpu_mesh,
            )
            race_found = False
          except Exception:  # pylint: disable=broad-exception-caught
            break
        else:
          if finding.category not in reported_exc_categories:
            reported_exc_categories.add(finding.category)
            detected.append(finding)
          break

      if race_found and not reported_race:
        reported_race = True
        detected.append(
            findings.VerificationFinding(
                category=findings.FindingCategory.DATA_RACE,
                severity=findings.Severity.ERROR,
                phase=_INTERPRET,
                op_name=op_name,
                message=(
                    "vector-clock race detector flagged a data race under"
                    f" CPU TPU interpret ({schedule_desc})"
                ),
            )
        )

      has_float_nan = any(
          np.issubdtype(a.dtype, np.floating) and np.isnan(a).any()
          for a in np_leaves
      )
      has_non_float_output = not checked_non_float_uninit and any(
          not np.issubdtype(a.dtype, np.floating) for a in np_leaves
      )
      if not reported_nan and (has_float_nan or has_non_float_output):
        checked_non_float_uninit = True
        # NaNs (or `iinfo.max`/`True` in integer/boolean outputs) can also come
        # from the computation itself, so they are only attributed to
        # uninitialized memory if zero-filling it avoids them.
        try:
          control, _ = _interpret_run(
              raw_fn,
              base_args,
              base_kwargs,
              make_interpret_params(
                  uninitialized_memory=findings.UninitMemoryMode.ZERO.value,
                  **{**schedule_params, "detect_races": False},
              ),
              cpu_device,
              cpu_mesh,
          )
        except Exception:  # pylint: disable=broad-exception-caught
          control = None  # The outputs cannot be attributed.
        message = (
            None
            if control is None
            else _uninitialized_memory_message(np_leaves, control)
        )
        if message is not None:
          reported_nan = True
          detected.append(
              findings.VerificationFinding(
                  category=findings.FindingCategory.NAN_OR_UNINIT_READ,
                  severity=findings.Severity.ERROR,
                  phase=_INTERPRET,
                  op_name=op_name,
                  message=f"{message} ({schedule_desc})",
              )
          )

      if baseline_leaves is None:
        baseline_leaves = np_leaves
        baseline_schedule = schedule_desc
      elif not reported_divergence:
        for out_idx, (ref_arr, cur_arr) in enumerate(
            zip(baseline_leaves, np_leaves)
        ):
          if ref_arr.dtype == np.bool_ or cur_arr.dtype == np.bool_:
            if not np.array_equal(ref_arr, cur_arr):
              reported_divergence = True
              mismatches = int(np.sum(ref_arr != cur_arr))
              detected.append(
                  findings.VerificationFinding(
                      category=findings.FindingCategory.SCHEDULE_DIVERGENCE,
                      severity=findings.Severity.ERROR,
                      phase=_INTERPRET,
                      op_name=op_name,
                      message=(
                          f"output[{out_idx}] differs across schedules"
                          f" ({baseline_schedule} vs {schedule_desc};"
                          f" {mismatches} boolean element(s) differ),"
                          " indicating schedule- or grid-order-dependent"
                          " behavior"
                      ),
                  )
              )
              break
            continue
          if np.issubdtype(ref_arr.dtype, np.integer) or np.issubdtype(
              cur_arr.dtype, np.integer
          ):
            if not np.array_equal(ref_arr, cur_arr):
              reported_divergence = True
              mismatches = int(np.sum(ref_arr != cur_arr))
              max_diff = int(
                  np.max(
                      np.abs(
                          ref_arr.astype(np.int64) - cur_arr.astype(np.int64)
                      )
                  )
              )
              detected.append(
                  findings.VerificationFinding(
                      category=findings.FindingCategory.SCHEDULE_DIVERGENCE,
                      severity=findings.Severity.ERROR,
                      phase=_INTERPRET,
                      op_name=op_name,
                      message=(
                          f"output[{out_idx}] differs across schedules"
                          f" ({baseline_schedule} vs {schedule_desc};"
                          f" {mismatches} integer element(s) differ,"
                          f" max_abs_diff={max_diff}), indicating schedule-"
                          " or grid-order-dependent behavior"
                      ),
                  )
              )
              break
            continue
          if not np.allclose(
              ref_arr,
              cur_arr,
              rtol=config.rtol,
              atol=config.atol,
              equal_nan=True,
          ):
            reported_divergence = True
            ref_f64 = ref_arr.astype(np.float64)
            cur_f64 = cur_arr.astype(np.float64)
            finite_mask = np.isfinite(ref_f64) & np.isfinite(cur_f64)
            if finite_mask.any():
              max_diff = float(
                  np.max(np.abs(ref_f64[finite_mask] - cur_f64[finite_mask]))
              )
              diff_detail = f"max_abs_diff={max_diff:.4e}"
            else:
              diff_detail = "non-finite mismatch"
            detected.append(
                findings.VerificationFinding(
                    category=findings.FindingCategory.SCHEDULE_DIVERGENCE,
                    severity=findings.Severity.ERROR,
                    phase=_INTERPRET,
                    op_name=op_name,
                    message=(
                        f"output[{out_idx}] differs across schedules"
                        f" ({baseline_schedule} vs {schedule_desc};"
                        f" {diff_detail}), indicating schedule-"
                        " or grid-order-dependent behavior"
                    ),
                )
            )
            break

  return findings.report_of(_INTERPRET, detected)
