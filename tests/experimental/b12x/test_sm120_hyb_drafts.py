# SPDX-License-Identifier: Apache-2.0
"""Joined HYB draft grouping, K order, FP16 scatter and dispatch contracts."""

import contextlib
import inspect
from dataclasses import replace
from types import FunctionType, SimpleNamespace

import numpy as np
import pytest
import torch

from b12x.moe._shared.p8.bvt33 import kernels_decode as dec
from b12x.moe._shared.p8.bvt33 import ops, runtime, tuning


def _cpu(fn, **overrides):
    """Execute the CuTe body with CPU implementations of leaf intrinsics."""
    fn = inspect.unwrap(fn)
    dsl = SimpleNamespace(
        const_expr=bool, range_constexpr=range, range=lambda *args, **kw: range(*args)
    )
    env = dict(cutlass=dsl, Int32=int, Int64=int, Uint32=int, Float32=float)
    return FunctionType(
        fn.__code__, fn.__globals__ | env | overrides, fn.__name__, fn.__defaults__
    )


def _group(ids, missing_w1, missing_w2, skip_negative=True):
    """Run the actual one-warp kernel, replaying the warp collectives."""
    half = ids.shape[1] // 2
    n = ids.size // 2
    experts = 1024
    keys = [None] * 32
    masks = [[False] * 32 for _ in range(2)]
    writes = {}

    def match(mask, key):
        assert mask == -1
        keys[lane] = key
        return sum(1 << i for i, k in enumerate(keys) if k == key)

    def ballot(flag):
        mask = next(votes)
        mask[lane] = flag
        return sum(1 << i for i, active in enumerate(mask) if active)

    def store(addr, value):
        if replay == 2:
            assert addr not in writes
            writes[addr] = value

    def offset(addr):
        table, byte = divmod(addr, 16384)
        assert table in (1, 2) and 0 <= byte // 8 < experts
        return -1 if byte // 8 in (missing_w1, missing_w2)[table - 1] else byte

    def ptr(addr):
        return SimpleNamespace(toint=lambda: addr)

    arch = SimpleNamespace(
        thread_idx=lambda: (lane, 0, 0),
        match_sync=match,
        vote_ballot_sync=ballot,
        popc=int.bit_count,
        brev=lambda x: int(f"{x:032b}"[::-1], 2),
        clz=lambda x: 32 - x.bit_length(),
    )
    cute = SimpleNamespace(arch=arch)
    kernel = dec.Bvt33GroupDraftRoutesKernel(
        experts=experts, half_topk=half, use_pdl=False
    )
    run = _cpu(
        kernel.kernel,
        cute=cute,
        b3_ld_nc_i32=lambda addr: int(ids.flat[addr // 4]),
        ld_global_u64=offset,
        b3_st_global_i32=store,
        _draft_slots=_cpu(dec._draft_slots, cute=cute),
    )
    # Learn the keys, then the ballots, then replay with the complete masks.
    for replay in range(3):
        for lane in range(32):
            votes = iter(masks)
            run(
                kernel,
                ptr(0),
                ptr(16384),
                ptr(32768),
                ptr(512),
                ptr(1024),
                n,
                int(skip_negative),
            )
    assert len(writes) == 2 * ids.size
    masked = [writes[512 + 4 * i] for i in range(ids.size)]
    groups = [writes[1024 + 4 * i] for i in range(ids.size)]
    unpack = _cpu(dec._draft_group)
    return masked, [unpack(g) for g in groups if g]


@pytest.mark.parametrize("half, rows", [(6, 3), (6, 2), (8, 3), (3, 3)])
@pytest.mark.parametrize("skip_negative", [False, True])
def test_draft_groups_cover_original_slots(half, rows, skip_negative):
    rng = np.random.default_rng(4)
    for picks in (
        np.arange(rows * half).reshape(rows, half),
        np.full((rows, half), 511),
        np.full((rows, half), -1),
        rng.integers(-1, 8, size=(rows, half)),
        np.arange(rows * half).reshape(rows, half) % half,
    ):
        ids = np.hstack((picks, np.where(picks < 0, -1, picks + 512)))
        for asymmetric in (False, True):
            if asymmetric:
                ids[-1, 0] = 1024
                ids[0, half] = -7
                ids[1, half + 1] = 1023
            masked, groups = _group(ids, {1, 515}, {2, 512}, skip_negative)
            expected = [
                i
                if 0 <= i < 1024 and not (skip_negative and i in (1, 2, 512, 515))
                else -1
                for i in ids.flat
            ]
            assert masked == expected
            shared = [routes[1] >= 0 for _, routes in groups]
            assert shared == sorted(shared, reverse=True)
            if not asymmetric:
                counts = np.unique(picks, return_counts=True)[1]
                assert len(groups) == 2 * sum((counts + 2) // 3)
            slots = []
            for i, (eid, routes) in enumerate(groups):
                assert routes[0] >= 0
                for r in routes:
                    if r >= 0:
                        assert expected[r] == eid
                        assert (r // half) % 2 == i % 2
                        slots.append(r)
            assert sorted(slots) == list(range(ids.size))


@pytest.mark.parametrize("rate", [0, 1, 3, 5, 6, 7, 8, 12])
@pytest.mark.parametrize("pre", [False, True])
def test_draft_k_loop_matches_individual_routes(rate, pre):
    """Match every partial bit for bit, counting weight loads and LUT gathers."""
    k = 640
    stride = dec._draft_row_bytes(k, pre)
    rng = np.random.default_rng(42)
    data = rng.standard_normal((3, k // 2, 2)).astype(np.float16).astype(np.float64)
    sf = rng.integers(118, 134, size=(3, k // 32))
    words = rng.integers(0, 2**32, size=(k // 64, 2, 2, 6), dtype=np.uint32).tolist()
    lut = rng.standard_normal((4096, 2)).astype(np.float16).astype(np.float64)
    loads, gathers = [], []

    def tile(addr, *args):
        loads.append(addr)
        i, offset = divmod(addr, ops.N32K64_RATE_SB_BYTES[rate])
        assert offset == 0 or (rate in (8, 12) and offset == 640)
        return words[i][int(offset != 0)]

    def pair(addr):
        row, off = divmod(addr, stride)
        assert off < (2 * k if pre else k)
        return data[row, off // (4 if pre else 2)]

    def scale(addr):
        row, off = divmod(addr, stride)
        assert k <= off < k + k // 32
        return sf[row, off - k]

    def gather(win, base, mask, shift, bits):
        gathers.append((base, win & mask))
        return lut[base // 2 + ((win & mask) % (1 << bits))]

    def dot(*args):
        acc = np.zeros(2, dtype=np.float64)
        for w, x in zip(args[:4], args[4:]):
            acc = (w * x + acc).astype(np.float16).astype(np.float64)
        return np.float32(sum(acc))

    def fma(a, b, c):
        return np.float32(float(a) * float(b) + float(c))

    decode = _cpu(
        ops.bvt33_gather_n32k64_ni,
        _extract_n32k64_win=_cpu(
            ops._extract_n32k64_win,
            b3_shf_r=lambda a, b, sh: ((a | (b << 32)) >> sh) & 0xFFFFFFFF,
        ),
        b33_hyb_d2_decode_u16=gather,
        b33_hyb_octant_decode_u16=gather,
    )
    env = dict(
        bvt33_ldg_n32k64_raw=tile,
        bvt33_halo_n32k64_const=lambda raw, *args: raw,
        bvt33_load_n32k64_const=tile,
        b3_ld_shared_v2_u32=lambda addr: (pair(addr), pair(addr + 4)),
        b3_ld_shared_u32=int,
        b33_e4m3x8_to_h2x4_unscaled=lambda a, b: (
            pair(a),
            pair(a + 2),
            pair(b),
            pair(b + 2),
        ),
        b3_ld_shared_u8=scale,
        b33_ue8m0_to_f32=lambda ue: 2.0 ** (int(ue) - 127),
        bvt33_gather_n32k64_ni=decode,
        b33_fma_f32=fma,
        b33_e4m3x2x4_dot_h2x4_f32=dot,
        bvt33_dot_n32k64_h2x4_ni=_cpu(
            ops.bvt33_dot_n32k64_h2x4_ni,
            bvt33_gather_n32k64_ni=decode,
            b33_e4m3x2x4_dot_h2x4_f32=dot,
        ),
    )
    grouped = _cpu(dec._n32k64_draft_loop, **env)
    single = _cpu(
        dec._n32k64_dec_preexp_loop if pre else dec._n32k64_dec_compact_loop, **env
    )
    sign = "pair_msb_swap" if rate in (8, 12) else "hash_msb_d2"
    for start, step in ((0, 2), (1, 2), (3, 4)):
        expected = []
        for row in range(3):
            loads.clear()
            gathers.clear()
            x = row * stride
            args = [0, x] + ([] if pre else [x + k])
            expected.append(
                single(
                    *args,
                    0,
                    start,
                    step,
                    k // 64,
                    k // 32,
                    3,
                    0,
                    rate,
                    True,
                    4096,
                    sign,
                )
            )
        ref_loads, ref_gathers = loads.copy(), gathers.copy()
        for rows in (1, 2, 3):
            loads.clear()
            gathers.clear()
            actual = grouped(
                0,
                0,
                0,
                start,
                3,
                0,
                rate,
                k,
                step,
                stride,
                rows,
                pre,
                True,
                4096,
                sign,
                ops.N32K64_DEFAULT_SBITS_PACKED,
            )
            assert loads == ref_loads
            assert gathers == ref_gathers
            ref = np.array(expected[:rows], dtype=np.float32).T
            got = np.array(actual, dtype=np.float32).reshape(4, rows)
            np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))


def _joined(device, pre=False, swap=False):
    """Small mixed-rate pool with one W2 K64 tail and asymmetric masks."""
    tensors = {}
    h, inter, experts = 512, 192, 24
    gen = torch.Generator().manual_seed(123)
    rates = (0, 1, 3, 5, 6, 7) + ((8, 12) if swap else ())
    for p, n, k, shift in (("w1", 2 * inter, h, 0), ("w2", h, inter, 3)):
        r = [rates[(i + shift) % len(rates)] for i in range(experts)]
        sizes = [(n // 32) * (k // 64) * ops.N32K64_RATE_SB_BYTES[i] for i in r]
        offsets = torch.tensor([0] + sizes[:-1], dtype=torch.int64).cumsum(0)
        offsets[1 if p == "w1" else 14] = -1
        tensors[p + "_expert_offsets"] = offsets
        tensors[p + "_expert_rates"] = torch.tensor(r, dtype=torch.uint8)
        tensors[p + "_codes"] = torch.randint(
            0, 256, (sum(sizes),), dtype=torch.uint8, generator=gen
        )
        tensors[p + "_row_scales"] = torch.rand((experts, n), generator=gen) * 0.05
    return runtime.Bvt33Pair8kNativeTPMoE(
        tensors,
        {},
        layer=0,
        tp_rank=0,
        world_size=1,
        device=device,
        hidden=h,
        intermediate=inter,
        topk=12,
        joined_half_topk=6,
        external_stream_pool=True,
        tile_layout="hyb_n32k64",
        sign_xor_mode="pair_msb_swap" if swap else "hash_msb_d2",
        dec_w1_pre_expand_x=pre,
    )


@pytest.mark.parametrize("sms", [48, 188])
def test_joined_draft_capacity_and_fallback(sms):
    select = runtime.Bvt33Pair8kNativeTPMoE.joined_decode_mode
    shape = dict(experts=384, hidden=5120, intermediate=1152, top_k=6)
    card = SimpleNamespace(compute_capability=(12, 0), sm_count=sms)
    query = tuning.Bvt33Query(
        backend=tuning.BVT33_BACKEND,
        package="",
        options="",
        num_tokens=3,
        num_experts=768,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=12,
        tile_layout="hyb_n32k64",
        joined_half_topk=6,
        regime0_max_r=96,
    )
    for rows in (1, 2, 3, 4, 5, 8, 16):
        mode = select(rows, **shape)
        assert mode == ("few" if rows <= 4 else "dispatch16" if rows == 16 else None)
        assert select(rows, **shape, tiled=True) is None
        q = replace(query, num_tokens=rows)
        arms = {cfg.arm for _, cfg in tuning.BVT33_TUNING.choices(q, card)}
        assert tuning.BVT33_TUNING.default_config(q, card).arm in arms
        assert arms == ({"m16_4w", "m16_8w"} if rows == 16 else {"dec_n16"})
    assert select(3, **(shape | {"experts": 513})) is None
    for bad in (dict(joined_half_topk=5), dict(num_experts=769), dict(num_tokens=17)):
        with pytest.raises(ValueError):
            tuning.BVT33_TUNING.validate_query(replace(query, **bad), card)


@pytest.mark.parametrize("rows", [3, 16])
@pytest.mark.parametrize("accumulate", [False, True])
def test_joined_draft_rounding(rows, accumulate):
    """Run one reduction lane. Missing picks must never read a poisoned row."""
    routes = torch.full((12, 4), float("nan"), dtype=torch.float16)
    routes[0] = torch.tensor([1.0, -1.0, 2**-8, -1.0])
    routes[1] = torch.tensor([2**-8, 0, 0, 0])
    routes[6] = torch.tensor([-1.0, 1.0, -1.0, 2**-8])
    routes[7] = torch.tensor([0, 2**-8, 0, 0])
    ids = [0, 1, -1, 768, -1, -1, 384, 385, -1, 1000, -1, -1]
    prev = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.bfloat16)
    stored = []

    def load_pairs(addr):
        values = prev if addr == 4096 else routes[addr // (5120 * 2)]
        return values[:2], values[2:]

    def ptr(addr):
        return SimpleNamespace(toint=lambda: addr)

    reduce = runtime.Bvt32ReduceTopkKernel(
        experts=768,
        topk=12,
        hidden=5120,
        joined_half_topk=6,
        accumulate_output=accumulate,
        use_pdl=False,
    )
    arch = SimpleNamespace(block_idx=lambda: (0, 0, 0), thread_idx=lambda: (0, 0, 0))
    lane = _cpu(
        reduce.kernel,
        cute=SimpleNamespace(arch=arch),
        b3_ld_nc_i32=lambda addr: ids[addr // 4],
        b3_ld_nc_f32=lambda addr: 1.0,
        b3_ld_cs_v2_u32=load_pairs,
        b3_unpack_h2_to_f32x2=lambda v: v.float(),
        b3_unpack_bf16x2_to_f32x2=lambda v: v.float(),
        b3_pack_f32x2_to_bf16x2=lambda a, b: torch.tensor([a, b]).bfloat16(),
        b3_st_global_v2_u32=lambda addr, lo, hi: stored.append(torch.cat((lo, hi))),
    )
    lane(reduce, ptr(0), ptr(0), ptr(0), ptr(4096), rows)
    left = routes[:2].float().sum(0)
    right = routes[6:8].float().sum(0)
    incoming = prev.float() if accumulate else 0.0
    if rows <= 4:
        expected = left.bfloat16().float() + right.bfloat16().float() + incoming
    else:
        expected = (left + incoming).bfloat16().float() + right
    assert len(stored) == 1
    assert torch.equal(stored[0], expected.bfloat16())


def test_draft_bundle_and_residency(monkeypatch):
    """Inspect the real bundle without putting mocks in the program cache."""
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(runtime, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(
        runtime, "_compile_bvt33_bundle", inspect.unwrap(runtime._compile_bvt33_bundle)
    )
    monkeypatch.setattr(runtime, "b12x_compile", lambda k, *args, **kwargs: k)
    monkeypatch.setattr(
        runtime, "compile_bvt33_mask_inactive_program", lambda *a, **kw: None
    )
    monkeypatch.setattr(runtime, "attach_programs", lambda bundle, *a: bundle)
    spec = runtime.Bvt33ProgramSpec(
        experts=768,
        hidden=5120,
        intermediate=1152,
        topk=12,
        joined_half_topk=6,
        external_stream_pool=True,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
    )
    for pre in (False, True):
        bundle = runtime.compile_bvt33_programs(
            replace(spec, dec_w1_pre_expand_x=pre), 3
        )
        assert bundle.route_grp_16.capacity == 1024
        assert bundle.group_drafts.half_topk == 6
        w1, w2 = bundle.dec_draft_w1, bundle.dec_draft_w2
        assert w1.w1 and not w2.w1
        assert 4 * w1.smem_words == (38912 if pre else 24032)
        assert 4 * w2.smem_words == 16128
        assert dec._decode_cta_limit(w1.smem_words, 4) == (2 if pre else 4)
        assert dec._decode_cta_limit(w2.smem_words, 4) == 4
    for fallback in (
        replace(spec, joined_half_topk=0, experts=384),
        replace(spec, joined_half_topk=2, topk=4),
        replace(spec, hidden=8192, dec_w1_pre_expand_x=True, lut_entries=32768),
    ):
        bundle = runtime.compile_bvt33_programs(fallback, 3)
        assert bundle.group_drafts is bundle.dec_draft_w1 is bundle.dec_draft_w2 is None


def test_draft_dispatch_and_scratch(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(runtime, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(runtime, "_ptr", lambda x: x.data_ptr())
    monkeypatch.setattr(runtime, "_ptr_addr", int)
    monkeypatch.setattr(runtime, "Int32", int)
    cpu = torch.device("cpu")
    obj = _joined(cpu)
    calls = {}

    def record(name):
        def launch(*args):
            assert name not in calls
            calls[name] = args

        return launch

    programs = runtime.Bvt33CompiledPrograms(
        **{
            name: record(name)
            for name in runtime.Bvt33CompiledPrograms.__dataclass_fields__
        }
    )
    obj.install_compiled_programs(programs)
    for rows, override in ((3, 0), (2, 0), (3, 1), (4, 0), (1, 0)):
        ids = torch.zeros(rows, 12, dtype=torch.int32)
        weights = torch.ones_like(ids, dtype=torch.float32)
        out = torch.zeros(rows, 512, dtype=torch.bfloat16)
        scratch = torch.empty(obj.scratch_specs(cpu, rows)[0].nbytes, dtype=torch.uint8)
        calls.clear()
        obj._run_chunk(
            None,
            ids,
            weights,
            out,
            scratch=scratch,
            prepacked_input=True,
            per_route_out=False,
            accumulate_output=True,
            force_dec_n_rep=override,
        )
        if rows in (1, 4) or override:
            assert "mask_inactive" in calls and "group_drafts" not in calls
            continue
        assert list(calls) == [
            "group_drafts",
            "dec_draft_w1",
            "dec_draft_w2",
            "reduce_topk_accum",
        ]
        group, w1, w2, reduce = calls.values()
        assert group[0] == ids.data_ptr()
        assert group[5:7] == (rows * 6, 1)
        assert w1[7] == w2[7] == group[4] and w1[8] == w2[5]
        assert reduce[:4] == (w2[8], group[3], weights.data_ptr(), out.data_ptr())
        assert w1[9] == w2[9] == rows * 12
        calls.clear()
        routes, fp16 = obj.run_routed_fc1_fc2(
            weights, ids, scratch=scratch, skip_negative_offsets=False
        )
        assert list(calls) == ["group_drafts", "dec_draft_w1", "dec_draft_w2"]
        assert calls["group_drafts"][6] == 0
        assert fp16 and routes.dtype == torch.float16
        assert routes.data_ptr() == calls["dec_draft_w2"][8]


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM12x",
)
@pytest.mark.parametrize("pre, swap", [(False, False), (True, True)])
def test_draft_cuda_bitwise_parity(pre, swap):
    device = torch.device("cuda", 0)
    obj = _joined(device, pre, swap)
    m = 3
    picks = torch.tensor(
        [[0, 1, 2, 3, 4, 5], [2, 6, 7, 0, 8, -1], [7, 2, 3, 0, 10, 11]],
        dtype=torch.int32,
        device=device,
    )
    ids = torch.cat((picks, torch.where(picks < 0, picks, picks + 12)), 1)
    gen = torch.Generator(device=device).manual_seed(7)
    weights = torch.rand((m, 6), device=device, generator=gen).repeat(1, 2)
    x = torch.randn((m, 512), device=device, generator=gen)
    x = (x * torch.tensor([0.01, 1.0, 5.0], device=device)[:, None]).bfloat16()
    prev = torch.randn((m, 512), device=device, generator=gen).bfloat16()
    size = obj.scratch_specs(device, m)[0].nbytes
    offsets, _ = runtime._bvt33_scratch_layout(
        obj.experts, obj.hidden, obj.intermediate, obj.topk, m, include_masked_ids=True
    )

    def run(rep, accumulate):
        # Poison the two scratch buffers differently to detect missing stores.
        scratch = torch.full(
            (size,), 0x55 if rep else 0xAA, dtype=torch.uint8, device=device
        )
        out = obj(
            x,
            weights,
            ids,
            prev.clone(),
            scratch=scratch,
            accumulate_output=accumulate,
            force_dec_n_rep=rep,
        )
        result = [out.view(torch.int16)]
        for name in ("d_act_raw", "route_output"):
            pos, length = offsets[name]
            result.append(scratch[pos : pos + length].view(torch.int16))
        return result

    for accumulate in (False, True):
        # n_rep=1 selects the original direct W1 and W2, with identical K stripes.
        ref = run(1, accumulate)
        got = run(0, accumulate)
        assert all(torch.equal(a, b) for a, b in zip(ref, got))
