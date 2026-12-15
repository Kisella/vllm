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
"""

from __future__ import annotations

import functools
import os
import traceback
from collections.abc import Callable
from typing import Any

import torch

_LWD_INDEX_GUARD_ENV = "VLLM_LWD_INDEX_GUARD"
_INT_INDEX_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)
_CALLER_FRAMES = 8
_GUARD_MODULE = "lwd_index_guard.py"
_installed = False


def lwd_index_guard_requested() -> bool:
    """Whether the guard was requested for this process; read once at install."""
    return os.environ.get(_LWD_INDEX_GUARD_ENV, "0") == "1"


def install_lwd_index_guard() -> None:
    """Install the guard once per process when ``VLLM_LWD_INDEX_GUARD=1``."""
    global _installed
    if _installed or not lwd_index_guard_requested():
        return
    _installed = True
    for name, check in _TENSOR_CHECKS.items():
        _lwd_patch(torch.Tensor, name, check, method=True)
    for name, check in _MODULE_CHECKS.items():
        _lwd_patch(torch, name, check, method=False)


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
