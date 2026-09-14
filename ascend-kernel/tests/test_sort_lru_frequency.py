#!/usr/bin/env python3
"""Tests for the packed-int32 sort_lru_frequency NPU operator."""

import collections

import pytest
import torch

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


def unpack_frequency(values):
    unsigned = values.to(torch.int64) & 0xFFFFFFFF
    return torch.bitwise_right_shift(unsigned, 16)


def make_input(batch_size, length, seed, frequency_mode="random"):
    assert length % 2 == 0
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(batch_size):
        ids = torch.randperm(length, generator=generator, dtype=torch.int64)
        if frequency_mode == "same":
            frequencies = torch.full((length,), 0xFFFF, dtype=torch.int64)
        elif frequency_mode == "boundary":
            frequencies = torch.arange(length, dtype=torch.int64) % 2
            frequencies[::2] = 0xFFFF
        else:
            frequencies = torch.randint(
                0, 0x10000, (length,), generator=generator, dtype=torch.int64
            )
        rows.append(((frequencies << 16) | ids).to(torch.int32))
    return torch.stack(rows)


def reference_sort(values):
    order = torch.argsort(unpack_frequency(values), dim=1, descending=True)
    return torch.gather(values, 1, order)


def assert_valid_result(source, result):
    assert result.shape == source.shape
    assert result.dtype == torch.int32
    result_key = unpack_frequency(result.cpu())
    assert torch.all(result_key[:, :-1] >= result_key[:, 1:])
    for source_row, result_row in zip(source.cpu().tolist(), result.cpu().tolist()):
        assert collections.Counter(source_row) == collections.Counter(result_row)


@pytest.mark.parametrize("length", [2, 32, 34, 3904, 3906])
@pytest.mark.parametrize("frequency_mode", ["random", "same", "boundary"])
def test_cpu_reference_invariants(length, frequency_mode):
    source = make_input(2, length, seed=length, frequency_mode=frequency_mode)
    result = reference_sort(source)
    assert_valid_result(source, result)


def npu_is_available():
    if torch_npu is None:
        return False
    try:
        return torch.npu.is_available()
    except Exception:
        return False


def load_extension():
    try:
        import ascend_kernel  # noqa: F401
    except ImportError:
        pytest.skip("ascend_kernel is not installed")


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("length", [2, 32, 34, 3904, 3906])
@pytest.mark.parametrize("frequency_mode", ["random", "same", "boundary"])
def test_npu_sort_lru_frequency(batch_size, length, frequency_mode):
    if not npu_is_available():
        pytest.skip("NPU is not available")
    load_extension()
    source = make_input(
        batch_size, length, seed=batch_size * 100000 + length,
        frequency_mode=frequency_mode
    )
    result = torch.ops.npu.sort_lru_frequency(source.npu()).cpu()
    assert_valid_result(source, result)


def test_npu_non_contiguous_input():
    if not npu_is_available():
        pytest.skip("NPU is not available")
    load_extension()
    source = make_input(2, 64, seed=7)
    non_contiguous = source.t().contiguous().t()
    assert not non_contiguous.is_contiguous()
    result = torch.ops.npu.sort_lru_frequency(non_contiguous.npu()).cpu()
    assert_valid_result(non_contiguous, result)


def run_simple_test():
    if not npu_is_available():
        print("NPU not available, CPU reference checks remain runnable with pytest")
        return True
    load_extension()
    source = make_input(1, 64, seed=1)
    result = torch.ops.npu.sort_lru_frequency(source.npu()).cpu()
    assert_valid_result(source, result)
    print("sort_lru_frequency functional test PASSED")
    return True


if __name__ == "__main__":
    run_simple_test()
