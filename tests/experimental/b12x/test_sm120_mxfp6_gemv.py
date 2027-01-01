# SPDX-License-Identifier: Apache-2.0
"""Packed W6A8 dispatch, PTX fragment layout and SM120 device parity."""

import inspect
from dataclasses import replace
from types import FunctionType, MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from b12x import gemm
from b12x._lib.fp6 import (
    as_grouped_mxfp6_scale_view,
    build_fp6_decode_lut,
    pack_fp6_codes_tensor,
)
from b12x._lib.intrinsics.reference import swizzle_block_scale
from b12x.gemm import _mxfp6_tc_gemv as tc
from b12x.gemm._preparation import _PreparedMXFP6Gemv
from b12x.gemm._tuning import MXFP6_GEMV, TUNING, operand_options, query_from_call
from b12x.preparation.types import DeviceIdentity, MemoryRequirements
from cuda.bindings import driver as cuda
from cutlass import Int32, cute

_SM120 = DeviceIdentity(
    vendor="NVIDIA", compute_capability=(12, 0), sm_count=188, product_name="Blackwell"
)


def _query(m, n, k, batch):
    return gemm.DenseGemmQuery(
        recipe="w6a8_e2m3",
        entry_point="gemm.mm",
        weight_storage="packed",
        output_dtype="bfloat16",
        output_mode="provided",
        alpha_mode="unit",
        batch=batch,
        max_rows=m,
        expected_m=m,
        in_features=k,
        out_features=n,
    )


@pytest.mark.parametrize("effort", ["off", "default", "audit"])
@pytest.mark.parametrize("batch,n,k", [(1, 1792, 5120), (8, 1024, 4096)])
def test_gemv_plan(effort, batch, n, k):
    query = replace(_query(3, n, k, batch), autotune_effort=effort)
    plan = gemm.plan(query)
    assert TUNING.default_config(query, _SM120) == MXFP6_GEMV
    search = TUNING.eligible_plan(query, _SM120)
    choices = search.candidates
    direct = [a for a, config in choices if config == MXFP6_GEMV]
    assert len(direct) == 1
    assert TUNING.lower(query, _SM120, direct[0]) == MXFP6_GEMV
    assert any(c.load_path == "tma" for _, c in choices) == (effort != "off")
    with pytest.raises(ValueError):
        TUNING.lower(query, _SM120, {**direct[0], "swap_ab": False})
    assert plan._memory_requirements(MXFP6_GEMV, _SM120) == MemoryRequirements()
    (job,) = plan._compile_jobs(MXFP6_GEMV, _SM120)
    assert job.factory.endswith(":compile_mxfp6_gemv")
    assert job.args[1:] == (n, k, batch)


@pytest.mark.parametrize(
    "changes",
    [
        {"max_rows": 9},
        {"recipe": "mxfp6_e2m3"},
        {"recipe": "w6a8_e3m2"},
        {"weight_storage": "expanded"},
        {"output_dtype": "float16"},
        {"output_mode": "functional"},
        {"alpha_mode": "tensor"},
        {"out_features": 264},
        {"overrides": {"load_path": "tma"}},
        {"rhs_prefetch_ready": True},
        {"workspace_form": "provided"},
        {},
    ],
)
def test_gemv_fallback(changes):
    query = replace(_query(3, 1024, 4096, 1), **changes)
    device = _SM120 if changes else replace(_SM120, compute_capability=(12, 1))
    assert TUNING.default_config(query, device) != MXFP6_GEMV
    with pytest.raises(ValueError, match="W6A8"):
        TUNING.validate_config(query, MXFP6_GEMV, device)


def _case(m, n, k, batch, narrow=False, device="cpu"):
    # Small dyadic values keep every partial sum exact in FP32, even when
    # the reference reduction order differs from the tensor core kernel.
    rng = torch.Generator().manual_seed(117)
    x = (torch.randint(-8, 9, (batch, m, k), generator=rng) / 4).to(torch.float8_e4m3fn)
    codes = torch.randint(64, (batch, n, k), generator=rng, dtype=torch.uint8)
    packed = pack_fp6_codes_tensor(codes)
    offset = 16 if narrow else 0
    w = torch.empty(packed.numel() + offset, dtype=torch.uint8, device=device)
    w = w[offset:].view_as(packed).copy_(packed)
    assert w.data_ptr() % 32 == offset

    def scale(data):
        sf = torch.randint(
            126, 129, (*data.shape[:2], k // 32), generator=rng, dtype=torch.uint8
        )
        physical = swizzle_block_scale(sf).to(device)
        view = as_grouped_mxfp6_scale_view(physical, data.size(1), k)
        return view, data * torch.exp2(sf.float() - 127).repeat_interleave(32, -1)

    sx, a = scale(x.float())
    sw, b = scale(build_fp6_decode_lut("e2m3")[codes.long()])
    expected = torch.bmm(a, b.transpose(1, 2)).bfloat16()
    out = torch.full((batch, m, n), torch.nan, device=device, dtype=torch.bfloat16)
    operands = (
        x.to(device).permute(1, 2, 0),
        sx,
        w.permute(1, 2, 0),
        sw,
        out.permute(1, 2, 0),
    )
    return operands, expected.permute(1, 2, 0)


def test_prepared_gemv_contract():
    x, sx, w, sw, out = _case(3, 144, 384, 2)[0]
    q = _query(3, 144, 384, 2)
    assert (
        query_from_call(
            (x, sx),
            (w, sw),
            out,
            entry_point="gemm.mm",
            options=dict(operand_options(q), c_dtype="bfloat16", expected_m=3),
        )
        == q
    )

    def program(a, sa, b, sb, c, stream):
        assert a is x and b is w and c is out and stream == 7
        assert sa.data_ptr() == sx.data_ptr() and sb.data_ptr() == sw.data_ptr()
        return c

    state = _PreparedMXFP6Gemv(q, x.device, program)
    args = {
        "a": x,
        "sfa": sx,
        "b": w,
        "sfb": sw,
        "alpha": None,
        "out": out,
        "workspace": None,
        "output_dtype": torch.bfloat16,
        "stream": 7,
    }
    assert state.run(**args) is out
    assert (
        state.run(**(args | {"sfa": sx.view(torch.uint8), "sfb": sw.view(torch.uint8)}))
        is out
    )
    misaligned = torch.empty(w.numel() + 1, dtype=w.dtype)[1:].as_strided(
        w.size(), w.stride()
    )
    for invalid in [
        {"a": x.new_empty(4, 384, 2)},
        {"sfa": sx.contiguous()},
        {"sfb": sw.float()},
        {"b": w.contiguous()},
        {"b": misaligned},
        {"alpha": torch.ones(1)},
        {"out": None},
        {"out": out.half()},
        {"workspace": torch.empty(1)},
    ]:
        with pytest.raises(ValueError):
            state.run(**(args | invalid))


def _run_warp_model(x, sx, w, sw, out):
    """Run the actual kernel body with vectorized 32-lane PTX instructions."""
    m, k, batch = x.shape
    n = w.size(0)
    op = tc.MXFP6MultiRowTCGemv(n, k, batch, aligned32=w.data_ptr() % 32 == 0)
    shared = np.empty(op.warps * tc._WARP_BYTES, dtype=np.uint8)
    global_bytes = {}

    def ptr(t):
        base = t.data_ptr()
        global_bytes[base] = t.view(torch.uint8).as_strided((t.numel(),), (1,)).numpy()
        return SimpleNamespace(toint=lambda: base)

    def load(addr, size):
        assert np.all(addr % size == 0)
        for base, data in global_bytes.items():
            if base <= addr.min() and addr.max() + size <= base + data.size:
                words = data[addr[:, None] - base + np.arange(size)]
                return tuple(np.split(words, size // 4, axis=1))
        raise AssertionError("out-of-bounds global load")

    def stage(addr, a, b, c, padding):
        assert np.unique(addr).size == 32 and np.all(addr % 16 == 0)
        shared.reshape(-1, 16)[addr // 16, :12] = np.concatenate((a, b, c), axis=1)

    def ldmatrix(addr):
        # Four 8x16 matrices. Each lane receives four adjacent codes per matrix.
        raw = shared.reshape(-1, 16)[addr // 16, :12]
        bits = np.unpackbits(raw, axis=1, bitorder="little")
        return bits.reshape(4, 32, 4, 6) @ (1 << np.arange(6))

    fp6 = build_fp6_decode_lut("e2m3").numpy()
    fp8 = torch.arange(256).byte().view(torch.float8_e4m3fn).float().numpy()

    def mma(*r, bid_a, tid_a, bid_b, tid_b):
        # PTX m16n8k32.row.col, scale_vec::1X. A takes a pair of
        # providers per quad, B takes one. C/D lane columns are adjacent.
        a = np.stack(r[4:8]).reshape(2, 16, 16)
        b = np.stack(r[8:10]).reshape(2, 8, 16)
        sa = r[10].reshape(8, 4, 4)[:, 2 * tid_a : 2 * tid_a + 2, bid_a].T.flatten()
        sb = r[11].reshape(8, 4, 4)[:, tid_b, bid_b]
        weights = fp6[np.concatenate(a, axis=1)] * np.exp2(
            sa.astype("f")[:, None] - 127
        )
        tokens = fp8[np.concatenate(b, axis=1)] * np.exp2(sb.astype("f")[:, None] - 127)
        product = weights @ tokens.T
        return np.stack(r[:4]) + product.reshape(2, 8, 4, 2).transpose(
            0, 3, 1, 2
        ).reshape(4, 32)

    partials = shared.view(np.float32).reshape(-1, 4)

    def save(addr, *v):
        partials[addr // 16] = np.stack(v, axis=1)

    class Threads:
        def __floordiv__(self, width):
            assert width == 32
            return warp

        def __mod__(self, width):
            return np.arange(width)

    arch = SimpleNamespace(
        thread_idx=lambda: (Threads(), 0, 0),
        block_idx=lambda: (tile, g, 0),
        sync_warp=lambda: None,
        sync_threads=lambda: None,
    )
    allocator = SimpleNamespace(allocate=lambda size, **kw: 0)
    env = {
        "Int32": np.int32,
        "Int64": np.int64,
        "Uint32": np.uint32,
        "Float32": np.float32,
        "BFloat16": torch.bfloat16,
        "cute": SimpleNamespace(
            arch=arch,
            make_rmem_tensor=lambda shape, dtype: np.empty((*shape, 32), dtype),
        ),
        "cutlass": SimpleNamespace(
            min=np.minimum,
            const_expr=bool,
            range_constexpr=range,
            range=lambda n, **kw: range(n),
            memory=SimpleNamespace(SmemAllocator=lambda: allocator),
        ),
        "shared_ptr_to_u32": int,
        "create_l2_evict_first_policy": lambda: None,
        "ld_global_nc_noalloc_evict_first_v8_b32": lambda p: load(p, 32),
        "ld_global_nc_noalloc_evict_first_v4_u32": lambda p, policy: load(p, 16),
        "ld_global_nc_u32": lambda p: load(p, 4)[0],
        "st_shared_v4_u32": stage,
        "_ldmatrix_fp6": ldmatrix,
        "mxfp6_mma_m16n8k32_f32_e2m3_e4m3": mma,
        "st_shared_v4_f32": save,
        "ld_shared_v4_f32": lambda addr: partials[addr // 16].T,
    }

    def cpu(fn):
        body = inspect.unwrap(fn)
        return FunctionType(body.__code__, body.__globals__ | env)

    env["mxfp6_swizzled_scale_offset"] = cpu(tc.mxfp6_swizzled_scale_offset)
    op._load_weights = MethodType(cpu(type(op)._load_weights), op)
    op._stage = MethodType(cpu(type(op)._stage), op)
    store = cpu(type(op)._store)

    def store_lanes(dst, acc, group_idx, first, rows, groups, quads):
        for lane in range(32):
            store(
                op,
                dst,
                torch.from_numpy(acc[:, lane]),
                group_idx,
                first,
                rows,
                groups[lane],
                quads[lane],
            )

    op._store = store_lanes
    kernel = cpu(type(op).kernel)
    args = [ptr(t) for t in (x, sx, w, sw)]
    flat = out.permute(2, 0, 1).view(-1)
    for g in range(batch):
        for tile in range(n // 16):
            # Each warp owns its staging memory. Run the reducer last.
            for warp in reversed(range(op.warps)):
                kernel(op, *args, flat, m)


@pytest.mark.parametrize(
    "m,n,k,batch",
    [
        (1, 16, 128, 1),
        (2, 32, 256, 1),
        (3, 144, 384, 2),
        (4, 16, 1280, 1),
        (5, 16, 2304, 1),
        (6, 16, 2944, 1),
        (7, 16, 4096, 8),
        (8, 32, 5120, 1),
    ],
)
@pytest.mark.parametrize("narrow", [False, True])
def test_warp_parity(m, n, k, batch, narrow):
    operands, expected = _case(m, n, k, batch, narrow)
    _run_warp_model(*operands)
    assert torch.equal(operands[-1], expected)


@pytest.mark.parametrize(
    "n,k,batch",
    [
        (1792, 5120, 1),
        (32768, 1280, 1),
        (1024, 4096, 8),
        (4608, 5120, 1),
        (5120, 2304, 1),
    ],
)
@pytest.mark.parametrize("aligned32", [False, True])
def test_sm120_offline_no_spills(n, k, batch, aligned32):
    # Assemble both weight-load widths without opening a GPU context.
    cute.compile(
        tc.MXFP6MultiRowTCGemv(n, k, batch, aligned32=aligned32),
        *tc._pointers((32,) * 5),
        Int32(3),
        cuda.CUstream(0),
        no_jit_engine=True,
        options=(
            "--gpu-arch sm_120a "
            "--ptxas-options='--warn-on-spills --warn-on-local-memory-usage --warning-as-error'"
        ),
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="requires SM120",
)
@pytest.mark.parametrize("n,k,batch", [(144, 384, 2), (128, 4096, 8), (256, 5120, 1)])
def test_sm120_gemv(n, k, batch):
    plan = gemm.plan(_query(8, n, k, batch))
    for m in (1, 3, 8):
        for narrow in (False, True):
            (x, sx, w, sw, out), expected = _case(m, n, k, batch, narrow, "cuda")
            gemm.mm((x, sx), (w, sw), out=out, plan=plan)
            assert plan.selection.config == MXFP6_GEMV
            assert torch.equal(out.cpu(), expected)
