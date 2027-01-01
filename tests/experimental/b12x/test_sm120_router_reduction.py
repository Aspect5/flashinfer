# SPDX-License-Identifier: Apache-2.0
"""Exercise the router's actual inline PTX on synthetic CPU warps."""

import inspect
import re
from types import FunctionType, SimpleNamespace

import numpy as np
import pytest

from b12x.moe._fused_router_topk import _warp_reduce_max_u64


class _Register:
    def __init__(self, value):
        self.value = value

    def ir_value(self, **kwargs):
        return self.value


def _warp_asm(dtype, args, text, constraints, **kwargs):
    """Evaluate the small unsigned REDUX/ballot sequence, one warp per row."""
    registers = {f"${i + 1}": arg for i, arg in enumerate(args)}
    registers["0"] = np.uint32(0)
    for statement in text.strip().strip("{}").split(";"):
        statement = statement.strip()
        if not statement or statement.startswith(".reg"):
            continue
        op, operands = statement.split(None, 1)
        parts = re.findall(r"[\w$]+", operands)
        dst, src = parts[0], parts[1:]
        if op == "mov.b64":
            if operands.startswith("{"):
                lo, hi, arg = parts
                registers[lo] = registers[arg].astype(np.uint32)
                registers[hi] = (registers[arg] >> 32).astype(np.uint32)
            else:
                lo, hi = (registers[x] for x in src)
                registers[dst] = (hi.astype(np.uint64) << 32) | lo
        elif op == "redux.sync.max.u32":
            assert int(src[1], 0) == 0xFFFFFFFF
            registers[dst] = registers[src[0]].max(axis=1, keepdims=True)
        elif op in ("setp.eq.u32", "setp.eq.u64"):
            registers[dst] = registers[src[0]] == registers[src[1]]
        elif op == "selp.b32":
            a, b, pred = (registers[x] for x in src)
            registers[dst] = np.where(pred, a, b)
        elif op == "vote.sync.ballot.b32":
            assert int(src[1], 0) == 0xFFFFFFFF
            bits = np.uint32(1) << np.arange(32, dtype=np.uint32)
            registers[dst] = (registers[src[0]] * bits).sum(axis=1, dtype=np.uint32)
        elif op == "bfind.u32":
            registers[dst] = np.array(
                [int(x).bit_length() - 1 for x in registers[src[0]]]
            )
        else:
            pytest.fail(f"Unhandled reduction instruction {statement}")
    return registers["$0"]


def _reduce(lanes, *, owner):
    op = inspect.unwrap(_warp_reduce_max_u64)
    env = dict(
        Int32=_Register,
        T=SimpleNamespace(i64=lambda: None, i32=lambda: None),
        llvm=SimpleNamespace(
            inline_asm=_warp_asm, AsmDialect=SimpleNamespace(AD_ATT=None)
        ),
    )
    # CuTe wraps both the input scalar and the output of inline_asm.
    env["Uint64"] = lambda x: x if isinstance(x, _Register) else _Register(x)
    run = FunctionType(op.__code__, op.__globals__ | env)
    return run(_Register(lanes), with_owner=owner, loc=None, ip=None)


@pytest.mark.parametrize("vectorized", [False, True])
def test_packed_score_ties_and_owner(vectorized):
    rng = np.random.default_rng(610)
    ids = np.arange(384, dtype=np.uint64)
    scores = rng.integers(0, 2**32, (1024, ids.size), dtype=np.uint64)
    # Tied scores, common high words, largest low word losing on the high
    # word, zero low word, and the all-invalid sentinel.
    scores[:512] &= 0xFFFF
    scores[0] = 0xFFFFFFFF
    scores[1] = 1
    scores[1, [31, 127, 256]] = 0xFFFF
    scores[2, 0] = 0xFFFF0000
    scores[2, 383] = 0xFFFEFFFF
    pairs = (scores << 16) | ids
    pairs[3] = 0
    if vectorized:
        lanes = pairs.reshape(-1, 3, 32, 4).max(axis=(1, 3))
    else:
        lanes = pairs.reshape(-1, 12, 32).max(axis=1)
    best, owner = _reduce(lanes, owner=True)
    expected = pairs.max(axis=1, keepdims=True)
    np.testing.assert_array_equal(best.value, expected)
    np.testing.assert_array_equal(_reduce(lanes, owner=False).value, expected)
    np.testing.assert_array_equal(
        lanes[np.arange(len(lanes)), owner.value], expected[:, 0]
    )
    assert owner.value[3] == 31
    assert owner.value[1] == 0  # lane zero owns expert 256 in both mappings


def test_full_unsigned_width_and_zero_low_word():
    rng = np.random.default_rng(120)
    lanes = rng.integers(0, 2**64, size=(4096, 32), dtype=np.uint64)
    lanes[0] = 0xFFFFFFFF
    lanes[0, 17] = 0xFFFFFFFF00000000
    lanes[1, 0] = 0xFFFFFFFFFFFFFFFF
    best, owner = _reduce(lanes, owner=True)
    np.testing.assert_array_equal(best.value, lanes.max(axis=1, keepdims=True))
    assert owner.value[0] == 17
