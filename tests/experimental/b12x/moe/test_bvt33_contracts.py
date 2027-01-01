"""Pure-CPU contract tests for BVT33 L2 persistence, clamped_relu2, decode planning, and determinism."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.p8.bvt33 import runtime as bvt33_runtime


def _make_fake_cuda(
    *,
    l2_total: int,
    max_persist: int,
    max_window: int,
    capturing: bool = False,
    set_attr_fail: bool = False,
):
    calls: dict[str, list[object]] = {
        "set_limit": [],
        "set_attr": [],
    }

    class _CUresult:
        CUDA_SUCCESS = 0
        CUDA_ERROR_INVALID_VALUE = 1

    class _CUlimit:
        CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 7

    class _CUdevice_attribute:
        CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38
        CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
        CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109

    class _CUaccessProperty:
        CU_ACCESS_PROPERTY_NORMAL = 0
        CU_ACCESS_PROPERTY_PERSISTING = 1
        CU_ACCESS_PROPERTY_STREAMING = 2

    class _CUstreamAttrID:
        CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
        CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1

    class _CUstreamCaptureStatus:
        CU_STREAM_CAPTURE_STATUS_NONE = 0
        CU_STREAM_CAPTURE_STATUS_ACTIVE = 1

    class _Window:
        base_ptr = 0
        num_bytes = 0
        hitRatio = 0.0
        hitProp = 0
        missProp = 0

    class _CUstreamAttrValue:
        def __init__(self) -> None:
            self.accessPolicyWindow = _Window()

    def cuDeviceGet(ordinal: int):
        return (_CUresult.CUDA_SUCCESS, int(ordinal))

    def cuDeviceGetAttribute(attr: int, _dev: int):
        mapping = {
            _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: l2_total,
            _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: max_persist,
            _CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: max_window,
        }
        return (_CUresult.CUDA_SUCCESS, mapping[attr])

    def cuStreamIsCapturing(_stream):
        status = (
            _CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE
            if capturing
            else _CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE
        )
        return (_CUresult.CUDA_SUCCESS, status)

    def cuCtxSetLimit(limit_kind: int, value: int):
        calls["set_limit"].append((limit_kind, int(value)))
        return (_CUresult.CUDA_SUCCESS,)

    def cuStreamSetAttribute(_stream, attr_id: int, attr_val):
        win = attr_val.accessPolicyWindow
        calls["set_attr"].append(
            (
                attr_id,
                int(win.base_ptr),
                int(win.num_bytes),
                float(win.hitRatio),
                win.hitProp,
                win.missProp,
            )
        )
        if set_attr_fail:
            return (_CUresult.CUDA_ERROR_INVALID_VALUE,)
        return (_CUresult.CUDA_SUCCESS,)

    fake = SimpleNamespace(
        CUresult=_CUresult,
        CUlimit=_CUlimit,
        CUdevice_attribute=_CUdevice_attribute,
        CUaccessProperty=_CUaccessProperty,
        CUstreamAttrID=_CUstreamAttrID,
        CUstreamCaptureStatus=_CUstreamCaptureStatus,
        CUstreamAttrValue=_CUstreamAttrValue,
        cuDeviceGet=cuDeviceGet,
        cuDeviceGetAttribute=cuDeviceGetAttribute,
        cuStreamIsCapturing=cuStreamIsCapturing,
        cuCtxSetLimit=cuCtxSetLimit,
        cuStreamSetAttribute=cuStreamSetAttribute,
    )
    return fake, calls


def test_bvt33_l2_persist_skips_compact_gb10_and_pins_resets_gb202(monkeypatch) -> None:
    mib = 1024 * 1024
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bvt33_runtime, "_L2_PERSIST_CAPS", {})
    monkeypatch.setattr(bvt33_runtime, "_L2_PERSIST_LIMIT_SET", {})

    # 1. GB10 (SM121): 24 MiB total L2, 18 MiB max persisting -> headroom < 32 MiB, must skip.
    fake_gb10, calls_gb10 = _make_fake_cuda(
        l2_total=24 * mib,
        max_persist=18 * mib,
        max_window=128 * mib,
    )
    monkeypatch.setattr(bvt33_runtime, "cuda", fake_gb10)
    dev0 = torch.device("cuda", 0)
    assert not bvt33_runtime._pin_ws_f32_accum_l2(0x10000, 18 * mib, dev0, object())
    assert not bvt33_runtime._pin_ws_f32_accum_l2(0x10000, 1 * mib, dev0, object())
    assert calls_gb10["set_limit"] == []
    assert calls_gb10["set_attr"] == []
    assert bvt33_runtime._L2_PERSIST_LIMIT_SET == {}

    # 2. GB202 (SM120): 96 MiB total L2, 64 MiB max persisting, 128 MiB max window.
    bvt33_runtime._L2_PERSIST_CAPS.clear()
    bvt33_runtime._L2_PERSIST_LIMIT_SET.clear()
    fake_gb202, calls_gb202 = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
    )
    monkeypatch.setattr(bvt33_runtime, "cuda", fake_gb202)
    stream = object()
    # 40 MiB accum -> 56 MiB headroom >= 32 MiB -> pins full 40 MiB.
    assert bvt33_runtime._pin_ws_f32_accum_l2(0x20000, 40 * mib, dev0, stream)
    assert calls_gb202["set_limit"] == [(7, 40 * mib)]
    assert calls_gb202["set_attr"][-1][1:3] == (0x20000, 40 * mib)
    assert bvt33_runtime._L2_PERSIST_LIMIT_SET[0] == 40 * mib

    # Reset clears window AND restores context limit back to 0.
    bvt33_runtime._reset_ws_f32_accum_l2(stream, dev0)
    assert calls_gb202["set_attr"][-1][1:3] == (0, 0)
    assert calls_gb202["set_limit"][-1] == (7, 0)
    assert bvt33_runtime._L2_PERSIST_LIMIT_SET[0] == 0

    # Exact 32 MiB headroom boundary (64 MiB on 96 MiB L2) is allowed.
    assert bvt33_runtime._pin_ws_f32_accum_l2(0x30000, 64 * mib, dev0, stream)
    bvt33_runtime._reset_ws_f32_accum_l2(stream, dev0)
    assert bvt33_runtime._L2_PERSIST_LIMIT_SET[0] == 0

    # Exceeding headroom or max_persist is skipped without touching cuCtxSetLimit.
    set_limit_before = len(calls_gb202["set_limit"])
    assert not bvt33_runtime._pin_ws_f32_accum_l2(0x40000, 65 * mib, dev0, stream)
    assert len(calls_gb202["set_limit"]) == set_limit_before


def test_bvt33_l2_persist_respects_stream_capture_and_restores_on_attr_error(
    monkeypatch,
) -> None:
    mib = 1024 * 1024
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bvt33_runtime, "_L2_PERSIST_CAPS", {})
    monkeypatch.setattr(bvt33_runtime, "_L2_PERSIST_LIMIT_SET", {})
    dev0 = torch.device("cuda", 0)
    stream = object()

    # During CUDA graph capture, cuCtxSetLimit must never be called on pin or reset.
    fake_cap, calls_cap = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
        capturing=True,
    )
    monkeypatch.setattr(bvt33_runtime, "cuda", fake_cap)
    assert not bvt33_runtime._pin_ws_f32_accum_l2(0x50000, 40 * mib, dev0, stream)
    assert calls_cap["set_limit"] == []
    bvt33_runtime._L2_PERSIST_LIMIT_SET[0] = 40 * mib
    bvt33_runtime._reset_ws_f32_accum_l2(stream, dev0)
    assert calls_cap["set_limit"] == []
    assert bvt33_runtime._L2_PERSIST_LIMIT_SET[0] == 40 * mib

    # If cuStreamSetAttribute fails after cuCtxSetLimit, limit is restored to previous value.
    bvt33_runtime._L2_PERSIST_CAPS.clear()
    bvt33_runtime._L2_PERSIST_LIMIT_SET.clear()
    fake_err, calls_err = _make_fake_cuda(
        l2_total=96 * mib,
        max_persist=64 * mib,
        max_window=128 * mib,
        capturing=False,
        set_attr_fail=True,
    )
    monkeypatch.setattr(bvt33_runtime, "cuda", fake_err)
    assert not bvt33_runtime._pin_ws_f32_accum_l2(0x60000, 40 * mib, dev0, stream)
    assert calls_err["set_limit"] == [(7, 40 * mib), (7, 0)]
    assert bvt33_runtime._L2_PERSIST_LIMIT_SET[0] == 0


def _make_cpu_bvt33_runtime(
    *,
    experts: int = 6,
    hidden: int = 512,
    inter: int = 256,
    topk: int = 2,
    activation: str = "silu",
    swiglu_limit: float = 10.0,
    tile_layout: str = "n16k128",
    sign_xor_mode: str = "pair_msb",
    deterministic_prefill: bool = False,
):
    from b12x.moe._shared.p8.bvt33.lut import (
        CODEC_CONTRACT_PAIR_E4M3_V1,
        build_canonical_pair8k_u16,
    )
    from b12x.moe._shared.p8.bvt33.runtime import Bvt33Pair8kNativeTPMoE

    gated = activation != "clamped_relu2"
    w1_rows = 2 * inter if gated else inter
    # Use rate 3 (2.5 bpw -> 640 B / 2048 elems superblock) across all experts.
    rate_id = 3
    sb_bytes = 640
    nb1 = (w1_rows * hidden // 2048) * sb_bytes
    nb2 = (hidden * inter // 2048) * sb_bytes
    w1_offs = [i * nb1 for i in range(experts)]
    w2_offs = [i * nb2 for i in range(experts)]
    tensors = {
        "w1_codes": torch.zeros((experts * nb1,), dtype=torch.uint8),
        "w1_expert_offsets": torch.tensor(w1_offs, dtype=torch.int64),
        "w1_expert_rates": torch.full((experts,), rate_id, dtype=torch.uint8),
        "w1_row_scales": torch.ones((experts, w1_rows), dtype=torch.float16) * 0.05,
        "w2_codes": torch.zeros((experts * nb2,), dtype=torch.uint8),
        "w2_expert_offsets": torch.tensor(w2_offs, dtype=torch.int64),
        "w2_expert_rates": torch.full((experts,), rate_id, dtype=torch.uint8),
        "w2_row_scales": torch.ones((experts, hidden), dtype=torch.float16) * 0.05,
        "codebook_lut_u16": build_canonical_pair8k_u16(),
    }
    meta = {
        "schema": "bvt33-pair8k-e4m3-tp2.v1",
        "codec_contract": CODEC_CONTRACT_PAIR_E4M3_V1,
        "activation": activation,
        "gated": "1" if gated else "0",
        "tile_layout": tile_layout,
        "sign_xor_mode": sign_xor_mode,
        "apply_h128_in": "1",
        "apply_h128_mid": "1",
        "num_experts": str(experts),
        "hidden_size": str(hidden),
        "local_intermediate_size": str(inter),
        "tp_size": "2",
        "rank": "0",
        "layer": "0",
    }
    rt = Bvt33Pair8kNativeTPMoE(
        tensors,
        meta,
        layer=0,
        tp_rank=0,
        world_size=2,
        device=torch.device("cpu"),
        topk=topk,
        hidden=hidden,
        intermediate=inter,
        gated=gated,
        activation=activation,
        swiglu_limit=swiglu_limit,
        tile_layout=tile_layout,
        sign_xor_mode=sign_xor_mode,
        use_pdl=False,
        deterministic_prefill=deterministic_prefill,
    )
    return rt, meta


def test_clamped_relu2_p8_attach_reattach_bind_and_mismatch_validation(
    tmp_path, monkeypatch
) -> None:
    from dataclasses import replace
    import pickle

    from b12x.moe import fused_moe
    from b12x.moe.fused_moe._impl import _validate_trellismx_binding
    from b12x.moe.fused_moe.trellismx_p8 import (
        TrellisMxP8IncompatibleError,
        _P8Scratch,
        _TrellisMxP8State,
        _scratch_specs,
        attach_trellismx_p8_runtime,
        prepare_trellismx_bvt32_experts,
    )
    from b12x.moe._shared.p8.bvt33.tuning import Bvt33LaunchConfig

    cpu = torch.device("cpu")
    rt, meta = _make_cpu_bvt33_runtime(
        activation="clamped_relu2",
        swiglu_limit=16.0,
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=2)
    assert bundle.plan.activation.nonlinearity == "clamped_relu2"
    assert bundle.plan.activation.swiglu_limit is None
    assert bundle.plan.activation.relu2_clamp_scale == 16.0

    # Deserializing (yielding an inert P8 descriptor) and invoking attach_trellismx_p8_runtime
    # must evaluate activation clamp validation via relu2_clamp_scale without TypeError: float(None).
    deserialized = pickle.loads(pickle.dumps(bundle))
    rt_bad_lim, _ = _make_cpu_bvt33_runtime(
        activation="clamped_relu2",
        swiglu_limit=8.0,
    )
    with pytest.raises(TrellisMxP8IncompatibleError, match="clamp limit"):
        attach_trellismx_p8_runtime(deserialized, rt_bad_lim)

    # Verify attach_trellismx_p8_runtime succeeds end-to-end on a clamped_relu2 bundle
    # with a matching bvt_pair_e4m3_v1 runtime (no TypeError: float(None)).
    import hashlib
    import importlib.util
    import sys

    from b12x.moe.fused_moe.trellismx_p8 import TrellisMxP8Backend
    from tests.experimental.b12x.moe import test_trellismx_p8_attachment as att_mod

    package = tmp_path / "b12x_fake_root"
    p8_dir = package / "moe" / "_shared" / "p8"
    p8_dir.mkdir(parents=True)
    runtime_file = p8_dir / "runtime.py"
    runtime_file.write_text(att_mod._RUNTIME_SOURCE)
    mod_spec = importlib.util.spec_from_file_location(
        "_test_fake_p8_runtime", runtime_file
    )
    assert mod_spec is not None and mod_spec.loader is not None
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules["_test_fake_p8_runtime"] = mod
    mod_spec.loader.exec_module(mod)
    monkeypatch.setattr(TrellisMxP8Backend, "root", lambda self: package)
    fake_backend = TrellisMxP8Backend(
        package="b12x",
        files={
            "moe/_shared/p8/runtime.py": hashlib.sha256(
                runtime_file.read_bytes()
            ).hexdigest()
        },
        upstream="test double",
    )
    try:
        t_att, m_att = att_mod._sidecar()
        base_bundle = att_mod._prepare(t_att, m_att)
        clamped_act = replace(
            base_bundle.plan.activation,
            nonlinearity="clamped_relu2",
            swiglu_limit=None,
            swiglu_alpha=None,
            swiglu_beta=None,
            relu2_clamp_scale=16.0,
        )
        clamped_impl_plan = replace(
            base_bundle.plan._impl,
            specs=tuple(
                replace(s, activation="clamped_relu2")
                for s in base_bundle.plan._impl.specs
            ),
        )
        clamped_bundle = replace(
            base_bundle,
            plan=replace(
                base_bundle.plan, activation=clamped_act, _impl=clamped_impl_plan
            ),
            _impl=replace(base_bundle._impl, plan=clamped_impl_plan),
        )
        fake_rt = mod.FakeP8Runtime(
            t_att,
            att_mod._record(clamped_bundle),
            top_k=att_mod._TOP_K,
            codec_contract="bvt_pair_e4m3_v1",
            activation="clamped_relu2",
            swiglu_limit=16.0,
        )
        attached_fake = attach_trellismx_p8_runtime(
            clamped_bundle, fake_rt, backend=fake_backend
        )
    finally:
        sys.modules.pop("_test_fake_p8_runtime", None)
    assert attached_fake.plan.activation.nonlinearity == "clamped_relu2"
    assert attached_fake.plan.activation.swiglu_limit is None
    assert attached_fake.plan.activation.relu2_clamp_scale == 16.0

    # plan_execution + _TrellisMxP8State.bind() produce a valid clamped_relu2 binding.
    plan = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=4, top_k=2),
    )
    assert plan.query.activation == "clamped_relu2"
    assert plan.query.clamp_scale == 16.0

    cfg = Bvt33LaunchConfig(arm="dec_n16")
    specs = _scratch_specs(cpu, rt.program_spec, 4, cfg)
    state = _TrellisMxP8State(
        experts=bundle,
        max_tokens=4,
        config=cfg,
        scratch=_P8Scratch(specs),
    )
    arena = torch.zeros(specs[0].nbytes, dtype=torch.uint8)
    binding = state.bind(
        a=torch.zeros((4, 512), dtype=torch.bfloat16),
        topk_ids=torch.zeros((4, 2), dtype=torch.int32),
        topk_weights=torch.full((4, 2), 0.5, dtype=torch.float32),
        scratch=(arena,),
    )
    assert binding.swiglu_limit is None
    assert binding.relu2_clamp_scale == 16.0

    # Mismatched or missing relu2_clamp_scale or non-None swiglu_limit must fail closed.
    with pytest.raises(ValueError, match="clamped_relu2"):
        _validate_trellismx_binding(replace(binding, relu2_clamp_scale=8.0), top_k=2)
    with pytest.raises(ValueError, match="clamped_relu2"):
        _validate_trellismx_binding(replace(binding, relu2_clamp_scale=None), top_k=2)
    with pytest.raises(ValueError, match="clamped_relu2"):
        _validate_trellismx_binding(replace(binding, swiglu_limit=16.0), top_k=2)


def test_planned_trellismx_bvt32_h128_wires_v9_direct_fp16(monkeypatch) -> None:
    from b12x.decode import (
        DecodeLayerConfig,
        _preparation as decode_prep,
        plan_decode_layer,
    )
    from b12x.preparation import DeviceIdentity

    plan = plan_decode_layer(
        backend="trellismx_p8",
        hidden_size=5120,
        experts=384,
        top_k=6,
        world_size=2,
        rank=0,
        max_tokens=16,
        p8_input_mode="bvt32_h128",
        fp16_route_output=True,
    )
    cfg = DecodeLayerConfig(transport="oneshot", use_pdl=True)
    dev = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )
    jobs = plan._compile_jobs(cfg, dev)
    post_jobs = [j for j in jobs if "compile_trellismx_decode_post_ffn" in j.factory]
    assert len(post_jobs) == 1
    assert dict(post_jobs[0].kwargs)["v9_direct_fp16"] is True
    assert dict(post_jobs[0].kwargs)["fp16_route_output"] is True

    # Non-bvt32_h128 modes keep v9_direct_fp16=False.
    plan_1p = plan_decode_layer(
        backend="trellismx_p8",
        hidden_size=5120,
        experts=384,
        top_k=6,
        world_size=2,
        rank=0,
        max_tokens=16,
        p8_input_mode="1plane",
        fp16_route_output=True,
    )
    post_jobs_1p = [
        j
        for j in plan_1p._compile_jobs(cfg, dev)
        if "compile_trellismx_decode_post_ffn" in j.factory
    ]
    assert len(post_jobs_1p) == 1
    assert dict(post_jobs_1p[0].kwargs)["v9_direct_fp16"] is False

    # p8_input_mode="bvt32_h128" with fp16_route_output=False must fail closed.
    with pytest.raises(ValueError, match="fp16_route_output=True"):
        plan_decode_layer(
            backend="trellismx_p8",
            hidden_size=5120,
            experts=384,
            top_k=6,
            world_size=2,
            rank=0,
            max_tokens=16,
            p8_input_mode="bvt32_h128",
            fp16_route_output=False,
        )

    # Verify _materialize also forwards v9_direct_fp16=True to compile_trellismx_decode_post_ffn.
    seen_post: dict[str, object] = {}
    from contextlib import nullcontext

    monkeypatch.setattr(decode_prep, "cuda_device_context", lambda _ord: nullcontext())
    monkeypatch.setattr(decode_prep, "load_programs", lambda _p: None)
    monkeypatch.setattr(
        decode_prep,
        "compile_trellismx_decode_pre_ffn",
        lambda _ord, **kw: SimpleNamespace(**kw),
    )

    def _fake_post(_ord, **kw):
        seen_post.update(kw)
        return SimpleNamespace(**kw)

    monkeypatch.setattr(decode_prep, "compile_trellismx_decode_post_ffn", _fake_post)
    sel = SimpleNamespace(config=cfg)
    state = plan._materialize(sel, SimpleNamespace(ordinal=0))
    assert seen_post["v9_direct_fp16"] is True
    assert state.post_runner.v9_direct_fp16 is True


def test_bvt33_plan_p8_execution_propagates_routing_deterministic_output() -> None:
    from b12x.moe import fused_moe
    from b12x.moe._shared.p8.bvt33.tuning import BVT33_TUNING, Bvt33LaunchConfig
    from b12x.moe.fused_moe.trellismx_p8 import prepare_trellismx_bvt32_experts
    from b12x.preparation import DeviceIdentity

    rt, meta = _make_cpu_bvt33_runtime(
        activation="silu",
        swiglu_limit=10.0,
        tile_layout="hyb_n32k64",
        sign_xor_mode="hash_msb_d2",
        deterministic_prefill=False,
    )
    bundle = prepare_trellismx_bvt32_experts(rt, meta, top_k=2)
    sm120 = DeviceIdentity(
        vendor="nvidia",
        product_name="RTX PRO 6000",
        compute_capability=(12, 0),
        sm_count=188,
    )

    # Without deterministic_output=True, prefill can race ws_f32 and defaults to ws_f32 on SM120.
    plan_default = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=2048, top_k=2),
        routing=fused_moe.RoutingSpec(deterministic_output=False),
    )
    assert plan_default.query.deterministic_prefill is False
    assert BVT33_TUNING.default_config(plan_default.query, sm120).arm == "ws_f32"

    # With routing.deterministic_output=True, ws_f32 is disallowed and ws_fp16 is chosen.
    plan_det = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=2048, top_k=2),
        routing=fused_moe.RoutingSpec(deterministic_output=True),
    )
    assert plan_det.query.deterministic_prefill is True
    det_arms = {cfg.arm for _, cfg in BVT33_TUNING.choices(plan_det.query, sm120)}
    assert "ws_f32" not in det_arms
    assert "ws_fp16" in det_arms
    assert BVT33_TUNING.default_config(plan_det.query, sm120).arm == "ws_fp16"
    plan_det_4k = fused_moe.plan_execution(
        experts=bundle,
        capacity=fused_moe.ExecutionCapacity(max_tokens=4096, top_k=2),
        routing=fused_moe.RoutingSpec(deterministic_output=True),
    )
    assert {cfg.arm for _, cfg in BVT33_TUNING.choices(plan_det_4k.query, sm120)} == {
        "ws_fp16"
    }

    with pytest.raises(ValueError, match="ws_f32"):
        BVT33_TUNING.validate_config(
            plan_det.query, Bvt33LaunchConfig(arm="ws_f32"), sm120
        )

    with pytest.raises(ValueError, match="deterministic_output"):
        fused_moe.plan_execution(
            experts=bundle,
            capacity=fused_moe.ExecutionCapacity(max_tokens=2048, top_k=2),
            routing=fused_moe.RoutingSpec(deterministic_output=True),
            override=Bvt33LaunchConfig(arm="auto"),
        )


@pytest.mark.parametrize("tile_layout", ["hyb_4x32", "hyb_n32k64"])
def test_bvt33_run_chunk_refuses_dec_n8_on_hybrid_layouts(
    monkeypatch, tile_layout: str
) -> None:
    from contextlib import nullcontext

    from b12x.moe._shared.p8.bvt33.runtime import Bvt33CompiledPrograms
    from b12x.moe._shared.p8.bvt33.tuning import Bvt33LaunchConfig

    rt, _ = _make_cpu_bvt33_runtime(
        tile_layout=tile_layout,
        sign_xor_mode="hash_msb_d2",
    )
    noop = lambda *a, **kw: None
    fake_progs = Bvt33CompiledPrograms(
        **{
            fname: (None if fname == "dec_w1_n8" else noop)
            for fname in Bvt33CompiledPrograms.__dataclass_fields__
        }
    )
    monkeypatch.setattr(rt, "_require_programs", lambda *a, **kw: fake_progs)
    monkeypatch.setattr(bvt33_runtime, "current_cuda_stream", lambda: object())
    monkeypatch.setattr(torch.cuda, "device", lambda _d: nullcontext())

    x = torch.zeros((2, 512), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int32)
    wts = torch.full((2, 2), 0.5, dtype=torch.float32)
    scratch = torch.zeros(
        (rt.scratch_specs(rt.device, 2)[0].nbytes,), dtype=torch.uint8
    )
    out = torch.empty((2, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="dec_n8"):
        rt._run_chunk(
            x,
            wts,
            ids,
            out,
            scratch=scratch,
            prepacked_input=False,
            per_route_out=False,
            config=Bvt33LaunchConfig(arm="dec_n8"),
        )
