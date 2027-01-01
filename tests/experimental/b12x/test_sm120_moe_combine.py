# SPDX-License-Identifier: Apache-2.0
"""CPU lane model for aligned and offset MoE exit buffers on graph replay."""

import inspect
from types import FunctionType, MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from b12x.moe import _fused_moe_combine_norm as combine


class _Array:
    def __init__(self, data, address, fp32=False):
        self.data = data
        self.address = address
        self.value_type = np.float32 if fp32 else object
        self.bytes = 4 if fp32 else 2

    def toint(self):
        return self.address

    def __getitem__(self, index):
        assert 0 <= index < self.data.size
        return self.data[index]


@pytest.mark.parametrize(
    "norm,fp32_gain,shared,residual",
    [
        (None, False, False, False),
        (None, False, True, True),
        ("fp32", True, False, True),
        ("fp32", False, True, False),
        ("fp64", True, True, True),
        ("fp64", False, False, False),
    ],
)
@pytest.mark.parametrize(
    "hidden,offset",
    [(1032, None), (1032, "expert"), (513, None), (16384, None), (8200, "expert")],
)
def test_combine_columns(norm, fp32_gain, shared, residual, hidden, offset):
    """Execute every thread with checked global addresses and a CPU block sum."""
    rows, k, token = 2, 6, 1
    op = combine._FusedMoeExit(hidden, k, shared, residual, norm, False, False, 4)
    rng = np.random.default_rng(190)
    arrays = {}

    def allocate(name, n, fp32=False):
        base = (len(arrays) + 1) << 24
        x = rng.integers(-8, 9, n).astype(np.float32) / 4
        arr = _Array(x, base + (2 if offset == name else 0), fp32)
        arrays[base] = arr
        return arr

    expert = allocate("expert", rows * k * hidden)
    add = allocate("shared", rows * hidden)
    skip = allocate("residual", rows * hidden)
    gain = allocate("gain", hidden, fp32_gain)
    dst = allocate("output", rows * hidden)
    dst.data = np.full((rows * hidden,), np.nan, dtype=np.float64)
    # Negative, out-of-range, and repeated sources. Even a NaN weight
    # on a masked source must not contaminate any column.
    indices = np.array([0] * k + [11, -1, 2, 12, 2, 0], dtype=np.int32)
    weights = np.array(
        [0] * k + [0.5, np.nan, 1.0, np.nan, -0.25, 2.0], dtype=np.float32
    )
    reference = np.zeros(hidden, dtype=np.float32)
    for index, weight in zip(indices[k:], weights[k:]):
        if 0 <= index < rows * k:
            reference += expert.data.reshape(-1, hidden)[index] * weight
    if shared:
        reference += add.data[hidden:]
    if residual:
        reference += skip.data[hidden:]

    eps = 1e-6
    dtype = np.float64 if norm == "fp64" else np.float32
    expected = reference.astype(dtype)
    wide = offset is None and hidden % 8 == 0
    width = 8 if wide else 1
    # Form the reference with the kernel's actual reduction tree. A flat
    # sum of 16K values can differ from the warp tree by an FP32 ulp.
    stride = op.threads * width
    sq = np.pad(expected * expected, (0, -hidden % stride))
    per_lane = sq.reshape(-1, op.threads, width).transpose(1, 0, 2)
    per_lane = per_lane.reshape(op.threads, -1)
    lane_sums = np.cumsum(per_lane, axis=1, dtype=dtype)[:, -1]
    warps = lane_sums.reshape(-1, 32)
    for delta in (16, 8, 4, 2, 1):
        warps = warps + warps[:, np.arange(32) ^ delta]
    total = np.cumsum(warps[:, 0], dtype=dtype)[-1]
    if norm:
        expected = expected * (dtype(1) / np.sqrt(total / dtype(hidden) + dtype(eps)))
        expected *= gain.data.astype(dtype)

    reads, writes, squares = [], [], []

    def vector(addr, words):
        assert addr % 16 == 0
        a = arrays[(addr >> 24) << 24]
        assert a.bytes * words == 16
        i = (addr - a.address) // a.bytes
        assert 0 <= i <= a.data.size - words
        return a.data[i : i + words]

    def fetch(addr, width):
        reads.append(addr)
        return tuple(vector(addr, width))

    def store(addr, packed):
        writes.append(addr)
        vector(addr, 8)[:] = packed

    def columns(ptr, index, values, width):
        if width == 8:
            return store_wide(ptr, index, values, width)
        assert width == 1 and 0 <= index < ptr.data.size
        ptr.data[index] = values[0]

    def reduce(value, partials):
        squares.append(value)
        return total

    arch = SimpleNamespace(
        block_idx=lambda: (token, 0, 0), thread_idx=lambda: (tid, 0, 0)
    )
    math = SimpleNamespace(
        sqrt=lambda x, **kw: np.sqrt(x),
        rsqrt=lambda x, **kw: np.float32(1.0) / np.sqrt(x),
    )
    allocator = SimpleNamespace(
        allocate_tensor=lambda element_type, layout, **kw: np.zeros(
            layout, dtype=element_type
        )
    )
    env = dict(
        Int32=int,
        Int64=int,
        Float32=np.float32,
        Float64=np.float64,
        cute=SimpleNamespace(
            make_rmem_tensor=np.zeros,
            make_layout=tuple,
            arch=arch,
            math=math,
        ),
        cutlass=SimpleNamespace(
            const_expr=bool,
            range_constexpr=range,
            range=lambda n, **kw: range(n),
            utils=SimpleNamespace(SmemAllocator=lambda: allocator),
        ),
        _load_bf16x8=lambda addr: fetch(addr, 8),
        ld_global_v4_f32=lambda addr: fetch(addr, 4),
        _store_bf16x8=store,
    )

    def cpu(fn):
        body = inspect.unwrap(fn)
        return FunctionType(body.__code__, body.__globals__ | env)

    store_wide = cpu(combine._store_columns)
    env.update(_load_columns=cpu(combine._load_columns), _store_columns=columns)
    op._block_sum = reduce
    op._combine = MethodType(cpu(combine._FusedMoeExit._combine), op)
    run = cpu(combine._FusedMoeExit.kernel)
    for tid in range(op.threads):
        run(op, expert, indices, weights, add, skip, gain, dst, rows, eps)

    assert len(writes) == (hidden // 8 if wide else 0)
    n_reads = 4 + shared + residual + (1 + fp32_gain if norm else 0)
    assert len(reads) == n_reads * len(writes)
    if norm:
        np.testing.assert_array_equal(squares, lane_sums)
        # These dyadic samples also have an exact, order-independent sum
        # in FP64, so this checks that each column was consumed once.
        assert np.sum(squares, dtype=np.float64) == np.sum(sq, dtype=np.float64)
    assert np.isnan(dst.data[:hidden]).all()
    actual = torch.from_numpy(dst.data[hidden:]).bfloat16()
    assert torch.equal(actual, torch.from_numpy(expected).bfloat16())


def test_active_pointer_alignment_on_replay():
    """Reusing one kernel with a different offset re-evaluates the vector guard."""
    kernel = combine._FusedMoeExit(5120, 2, True, True, "fp32", False, False)
    selected = []
    kernel._combine = lambda *args: selected.append(args[-1])
    mock = SimpleNamespace(
        arch=SimpleNamespace(block_idx=lambda: (0, 0, 0)),
        make_rmem_tensor=np.zeros,
        make_layout=tuple,
    )
    utils = SimpleNamespace(
        SmemAllocator=lambda: SimpleNamespace(allocate_tensor=lambda **kw: object())
    )
    fn = inspect.unwrap(combine._FusedMoeExit.kernel)
    run = FunctionType(
        fn.__code__,
        fn.__globals__
        | dict(
            Int32=int,
            Int64=int,
            Float32=np.float32,
            cute=mock,
            cutlass=SimpleNamespace(
                range_constexpr=range, const_expr=bool, utils=utils
            ),
        ),
    )
    for shifted in range(-1, 5):
        buffers = [_Array(None, 16 + 2 * (i == shifted)) for i in range(5)]
        run(kernel, buffers[0], [0, 0], [1, 1], *buffers[1:], 1, 1e-6)
    assert selected == [8, 1, 1, 1, 1, 1]
