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
