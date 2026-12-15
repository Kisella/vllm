# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.v1.lwd_observability.lwd_index_guard import _TENSOR_CHECKS, lwd_check_index


def test_in_range_index_passes() -> None:
    """Rows of the indexed dimension, negative form included, are legal."""
    bound = 6
    index = torch.tensor([0, 5, -6, -1], dtype=torch.int64)
    lwd_check_index(index, bound, "index_select", 0)


def test_out_of_range_high_raises() -> None:
    """The reported failure: an index past the last row names op, dim and bound."""
    with pytest.raises(IndexError) as excinfo:
        lwd_check_index(torch.tensor([0, 16], dtype=torch.int64), 6, "index_copy_", 1)
    message = str(excinfo.value)
    assert "op=index_copy_ dim=1 bound=6" in message
    assert "index_max=16" in message


def test_out_of_range_low_raises() -> None:
    """An index before the first row is out of range as well."""
    with pytest.raises(IndexError):
        lwd_check_index(torch.tensor([-7], dtype=torch.int64), 6, "gather", 0)


def test_non_integer_and_empty_index_are_skipped() -> None:
    """Masks, float tensors and empty index tensors carry no row address."""
    lwd_check_index(torch.tensor([True, False]), 1, "getitem", 0)
    lwd_check_index(torch.tensor([16.0]), 6, "index_select", 0)
    lwd_check_index(torch.empty(0, dtype=torch.int64), 6, "index_select", 0)


def test_index_copy_checker_takes_the_source_argument() -> None:
    """index_copy_(dim, index, source) must be guarded, not rejected by arity."""
    check = _TENSOR_CHECKS["index_copy_"]
    target = torch.zeros(6, 2)
    check(target, 0, torch.tensor([1, 5], dtype=torch.int64), torch.zeros(2, 2))
    with pytest.raises(IndexError):
        check(target, 0, torch.tensor([6], dtype=torch.int64), torch.zeros(1, 2))
