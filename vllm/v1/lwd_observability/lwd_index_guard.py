# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in bounds guard for the device index ops of an LWD step.

An out-of-range advanced index on the device is reported by the CANN
``IndexCheck`` kernel as a vector-core exception, which the runtime only
surfaces at the next host synchronisation: the Python traceback then points at
an unrelated copy (see the ``torch.tensor(indices, device=...)`` reports in
``LwdAscendCloudInputAssembler._broadcast_lookahead``), and the failing op is
only visible in plog. With the guard installed, every index-family call
validates its index tensor first and raises at the call that carries the bad
index.

Every guarded call costs one device synchronisation, so this is a debugging aid
and stays off unless ``VLLM_LWD_INDEX_GUARD=1``. Calls issued while a graph is
being captured are skipped: a synchronisation there fails the capture instead
of reporting the index.

``VLLM_LWD_INDEX_GUARD=probe`` installs a cheaper variant for cases where the
per-call synchronisation itself hides the bug (a race on a reused buffer stops
reproducing once every index is preceded by a full stream wait). The probe runs
the bounds test on the device, records the first offending call of the step in a
small device buffer, and reads that buffer back once per step through
``lwd_flush_index_probe``.
"""

from __future__ import annotations

import functools
import os
import sys
import traceback
from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_LWD_INDEX_GUARD_ENV = "VLLM_LWD_INDEX_GUARD"
_INT_INDEX_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)
_CALLER_FRAMES = 8
_GUARD_MODULE = "lwd_index_guard.py"
_CHECK_MODE = "1"
_PROBE_MODE = "probe"
_PROBE_OP_IDS: tuple[str, ...] = ("index_select", "index_copy_", "index_add_", "gather")
_PROBE_CALLER_FRAMES = 6
_installed = False
_guard_mode = ""
# Device buffer per device: [op id, dim, bound, worst index], all -1 when clean.
_probe_states: dict[Any, torch.Tensor] = {}
# Last observed Python call site per probe op, reported when the flush fires.
_probe_callers: dict[int, str] = {}
# Number of guarded calls so far, and whether the first flush was announced.
_probe_calls = 0
_probe_flush_announced = False


def lwd_index_guard_requested() -> bool:
    """Whether the guard was requested for this process; read once at install."""
    return os.environ.get(_LWD_INDEX_GUARD_ENV, "0") in (_CHECK_MODE, _PROBE_MODE)


def install_lwd_index_guard() -> None:
    """Install the guard once per process when ``VLLM_LWD_INDEX_GUARD`` is set."""
    global _installed, _guard_mode
    if _installed or not lwd_index_guard_requested():
        return
    _installed = True
    _guard_mode = os.environ.get(_LWD_INDEX_GUARD_ENV, "0")
    if _guard_mode == _PROBE_MODE:
        # Only the four writer/reader ops are wrapped: ``__getitem__`` and
        # ``__setitem__`` stay untouched so ``torch.compile`` keeps working and
        # the probe cannot change which code paths run.
        logger.info(
            "[LWD] index probe installed: ops=%s, one read-back per step",
            ",".join(_PROBE_OP_IDS),
        )
        for op_id, name in enumerate(_PROBE_OP_IDS):
            _lwd_patch(torch.Tensor, name, _lwd_probe_checker(op_id), method=True)
        _lwd_patch(torch, "index_select", _lwd_probe_checker(0), method=False)
        _lwd_patch(torch, "gather", _lwd_probe_checker(3), method=False)
        return
    for name, check in _TENSOR_CHECKS.items():
        _lwd_patch(torch.Tensor, name, check, method=True)
    for name, check in _MODULE_CHECKS.items():
        _lwd_patch(torch, name, check, method=False)


def lwd_flush_index_probe() -> None:
    """Read the probe buffer once (one synchronisation) and raise if it fired.

    Meant to be called once per model step, outside graph capture, so that the
    probe never synchronises in the middle of the batch and therefore never
    changes the timing that triggers the bug.
    """
    if _guard_mode != _PROBE_MODE or not _probe_states:
        return
    global _probe_flush_announced
    if not _probe_flush_announced:
        _probe_flush_announced = True
        logger.info(
            "[LWD] index probe: first read-back after %d guarded calls",
            _probe_calls,
        )
    for state in _probe_states.values():
        op_id, dim, bound, worst = (int(value) for value in state.tolist())
        if op_id < 0:
            continue
        state.fill_(-1)
        op = _PROBE_OP_IDS[op_id] if 0 <= op_id < len(_PROBE_OP_IDS) else f"op#{op_id}"
        raise IndexError(
            "[LWD] index out of range: "
            f"op={op} dim={dim} bound={bound} index_max={worst} "
            f"at {_probe_callers.get(op_id, 'unknown')}"
        )


def _lwd_probe_state(device: torch.device) -> torch.Tensor:
    state = _probe_states.get(device)
    if state is None:
        state = torch.full((4,), -1, dtype=torch.int64, device=device)
        _probe_states[device] = state
    return state


def _lwd_probe_checker(op_id: int) -> Callable[..., None]:
    def check(
        target: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # index_copy_/index_add_/index_fill_ take a source or a value after the
        # index; the bound only depends on the target and the index.
        del args, kwargs
        if not isinstance(index, torch.Tensor) or index.dtype not in _INT_INDEX_DTYPES:
            return
        if index.numel() == 0 or dim >= target.dim() or _lwd_graph_capturing():
            return
        bound = int(target.shape[dim])
        if bound <= 0:
            return
        global _probe_calls
        _probe_calls += 1
        _probe_callers[op_id] = _lwd_quick_callers()
        _lwd_probe_record(op_id, dim, bound, index)

    return check


def _lwd_probe_record(
    op_id: int,
    dim: int,
    bound: int,
    index: torch.Tensor,
) -> None:
    """Record the first offender of the step, on the device, without a sync."""
    state = _lwd_probe_state(index.device)
    device = index.device
    bad = (index < -bound) | (index >= bound)
    worst = torch.where(bad, index, torch.full_like(index, -1)).max()
    take = (worst >= 0) & (state[0] < 0)
    state[0] = torch.where(take, torch.tensor(op_id, dtype=torch.int64, device=device), state[0])
    state[1] = torch.where(take, torch.tensor(dim, dtype=torch.int64, device=device), state[1])
    state[2] = torch.where(take, torch.tensor(bound, dtype=torch.int64, device=device), state[2])
    state[3] = torch.where(take, worst, state[3])


def _lwd_quick_callers() -> str:
    frames: list[str] = []
    frame = sys._getframe(1)
    while frame is not None and len(frames) < _PROBE_CALLER_FRAMES:
        if not frame.f_code.co_filename.endswith(_GUARD_MODULE):
            frames.append(
                f"{os.path.basename(frame.f_code.co_filename)}:"
                f"{frame.f_lineno}:{frame.f_code.co_name}"
            )
        frame = frame.f_back
    return " <- ".join(frames)


def lwd_check_index(index: torch.Tensor, bound: int, op: str, dim: int) -> None:
    """Raise when ``index`` holds a value outside ``[-bound, bound)``.

    Args:
        index: Index tensor of a device index op.
        bound: Size of the indexed dimension.
        op: Name of the guarded call, for the error message.
        dim: Indexed dimension, for the error message.

    Raises:
        IndexError: The index tensor addresses a row outside the dimension.
    """
    if index.dtype not in _INT_INDEX_DTYPES:
        return
    if index.numel() == 0 or bound <= 0 or _lwd_graph_capturing():
        return
    if not bool(((index < -bound) | (index >= bound)).any()):
        return
    raise IndexError(
        "[LWD] index out of range: "
        f"op={op} dim={dim} bound={bound} "
        f"index_min={int(index.min())} index_max={int(index.max())} "
        f"index_shape={tuple(index.shape)} index_dtype={index.dtype} "
        f"at {_lwd_describe_callers()}"
    )


def _lwd_patch(owner: Any, name: str, check: Callable[..., None], *, method: bool) -> None:
    original = getattr(owner, name, None)
    if original is None:
        return
    wrapper = (
        _lwd_method_wrapper(original, check)
        if method
        else _lwd_function_wrapper(original, check)
    )
    setattr(owner, name, wrapper)


def _lwd_method_wrapper(
    original: Callable[..., Any],
    check: Callable[..., None],
) -> Callable[..., Any]:
    @functools.wraps(original)
    def guarded(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        check(self, *args, **kwargs)
        return original(self, *args, **kwargs)

    return guarded


def _lwd_function_wrapper(
    original: Callable[..., Any],
    check: Callable[..., None],
) -> Callable[..., Any]:
    @functools.wraps(original)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        check(*args, **kwargs)
        return original(*args, **kwargs)

    return guarded


def _lwd_graph_capturing() -> bool:
    for namespace in ("npu", "cuda"):
        accelerator = getattr(torch, namespace, None)
        is_capturing = getattr(accelerator, "is_current_stream_capturing", None)
        if is_capturing is None:
            continue
        try:
            if is_capturing():
                return True
        except RuntimeError:
            # An accelerator that is not initialised here holds no capture.
            continue
    return False


def _lwd_describe_callers() -> str:
    frames = [
        frame
        for frame in traceback.extract_stack()[:-1]
        if not frame.filename.endswith(_GUARD_MODULE)
    ]
    return " <- ".join(
        f"{os.path.basename(frame.filename)}:{frame.lineno}:{frame.name}"
        for frame in frames[-_CALLER_FRAMES:]
    )


def _lwd_check_dim_index(target: torch.Tensor, index: Any, op: str, dim: int) -> None:
    if isinstance(index, torch.Tensor) and dim < target.dim():
        lwd_check_index(index, int(target.shape[dim]), op, dim)


def _lwd_check_key(target: torch.Tensor, key: Any, op: str) -> None:
    """Guard ``x[...]`` keys: one tensor per consumed dimension."""
    if not isinstance(key, tuple):
        _lwd_check_dim_index(target, key, op, 0)
        return
    dim = 0
    for entry in key:
        if entry is Ellipsis:
            return
        if entry is None:
            continue
        if isinstance(entry, torch.Tensor):
            _lwd_check_dim_index(target, entry, op, dim)
        dim += 1


def _lwd_dim_checker(op: str) -> Callable[..., None]:
    def check(
        target: torch.Tensor,
        dim: int,
        index: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # index_copy_/index_add_/index_fill_ take a source or a value after the
        # index; the bound only depends on the target and the index.
        del args, kwargs
        lwd_check_index(index, int(target.shape[dim]), op, dim)

    return check


def _lwd_check_index_put(
    target: torch.Tensor,
    indices: Any,
    values: Any = None,
    accumulate: bool = False,
    **_: Any,
) -> None:
    del values, accumulate
    _lwd_check_key(target, indices, "index_put_")


def _lwd_check_getitem(target: torch.Tensor, key: Any) -> None:
    _lwd_check_key(target, key, "getitem")


def _lwd_check_setitem(target: torch.Tensor, key: Any, value: Any) -> None:
    del value
    _lwd_check_key(target, key, "setitem")


_TENSOR_CHECKS: dict[str, Callable[..., None]] = {
    "index_select": _lwd_dim_checker("index_select"),
    "index_copy_": _lwd_dim_checker("index_copy_"),
    "index_add_": _lwd_dim_checker("index_add_"),
    "index_fill_": _lwd_dim_checker("index_fill_"),
    "index_put_": _lwd_check_index_put,
    "gather": _lwd_dim_checker("gather"),
    "__getitem__": _lwd_check_getitem,
    "__setitem__": _lwd_check_setitem,
}

_MODULE_CHECKS: dict[str, Callable[..., None]] = {
    "index_select": _lwd_dim_checker("index_select"),
    "gather": _lwd_dim_checker("gather"),
}
