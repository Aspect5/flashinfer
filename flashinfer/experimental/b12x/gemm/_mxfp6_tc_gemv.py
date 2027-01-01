# SPDX-License-Identifier: Apache-2.0
"""SM120 W6A8 decode, using packed E2M3 weights as the MMA's 16-row operand.

Each CTA computes up to eight tokens by sixteen features. A warp stages two
K128 tiles at a time. Each lane reads one 96-byte packed row and pads each
group of 16 codes to 16 bytes in shared memory. LDMATRIX expands the codes
directly into the four registers of an m16n8k32 A fragment. Both operands
keep the original UE8M0 scales, one byte per K32.
"""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.fp6 import (
    mxfp6_mma_m16n8k32_f32_e2m3_e4m3,
    mxfp6_swizzled_scale_offset,
)
from b12x._lib.intrinsics.atomics import ld_shared_v4_f32, st_shared_v4_f32
from b12x._lib.intrinsics.memory import (
    create_l2_evict_first_policy,
    ld_global_nc_noalloc_evict_first_v4_u32,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.utils.device import cuda_stream_from_int_or_current, current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


@dsl_user_op
def _ldmatrix_fp6(addr: Int32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [addr.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n16.x4.shared.b8x16.b6x16_p32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


_WARP_BYTES = 2 * 128 * 16


class MXFP6MultiRowTCGemv:
    def __init__(self, n: int, k: int, batch: int, *, aligned32: bool):
        if n <= 0 or n % 16 or k <= 0 or k % 128 or not 1 <= batch <= 65535:
            raise ValueError(
                "W6A8 GEMV requires N16 and K128 tiles and a batch in [1, 65535]"
            )
        self.n, self.k, self.batch = n, k, batch
        self.aligned32 = aligned32
        self.k_tiles = k // 128
        # Each warp takes a pair of K128 tiles per step. Balance the
        # pairs over at most ten warps (40 KiB of shared memory per CTA).
        pairs = (self.k_tiles + 1) // 2
        self.steps = (pairs + 9) // 10
        self.warps = (pairs + self.steps - 1) // self.steps

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        sx: cute.Pointer,
        w: cute.Pointer,
        sw: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        output = cute.make_tensor(
            out, cute.make_layout((Int64(rows) * self.n * self.batch,))
        )
        self.kernel(x, sx, w, sw, output, rows).launch(
            grid=(self.n // 16, self.batch, 1),
            block=(self.warps * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _load_weights(self, src: Int64):
        if cutlass.const_expr(self.aligned32):
            words = (
                ld_global_nc_noalloc_evict_first_v8_b32(src)
                + ld_global_nc_noalloc_evict_first_v8_b32(src + 32)
                + ld_global_nc_noalloc_evict_first_v8_b32(src + 64)
            )
        else:
            policy = create_l2_evict_first_policy()
            words = ()
            for i in cutlass.range_constexpr(6):
                words = words + ld_global_nc_noalloc_evict_first_v4_u32(
                    src + 16 * i, policy
                )
        return words

    @cute.jit
    def _stage(self, words, dst: Int32):
        # [K16, feature, byte]. Each group of eight lanes writes 128
        # consecutive bytes, also the row addresses for one m8n16 matrix.
        # LDMATRIX ignores the fourth word, so reuse the next input word
        # when available without reading past the end of the packed row.
        for i in cutlass.range_constexpr(8):
            st_shared_v4_u32(
                dst + i * 256,
                words[3 * i],
                words[3 * i + 1],
                words[3 * i + 2],
                words[3 * i + 3] if i < 7 else Uint32(0),
            )

    @cute.jit
    def _store(self, output, acc, batch, first, rows, group, quad):
        # D is feature-major. The two columns of a lane are adjacent tokens.
        for i in cutlass.range_constexpr(2):
            row = quad * 2 + i
            if row < rows:
                idx = (Int64(batch) * rows + row) * self.n + first + group
                output[idx] = acc[i].to(BFloat16)
                output[idx + 8] = acc[i + 2].to(BFloat16)

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        sx: cute.Pointer,
        w: cute.Pointer,
        sw: cute.Pointer,
        output: cute.Tensor,
        rows: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        tile, batch, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.batch == 1):
            batch = Int32(0)
        warp, lane = tid // 32, tid % 32
        group, quad = lane // 4, lane % 4
        first = tile * 16
        token = cutlass.min(group, rows - 1)
        storage = cutlass.memory.SmemAllocator().allocate(
            self.warps * _WARP_BYTES, byte_alignment=16
        )
        base = shared_ptr_to_u32(storage)
        stage = base + warp * _WARP_BYTES
        dst = stage + (lane // 16) * 2048 + (lane % 16) * 16
        w_row = Int64(batch) * self.n + first + lane % 16
        w_base = Int64(w.toint()) + w_row * (self.k_tiles * 96)
        x_base = Int64(x.toint()) + (Int64(batch) * rows + token) * self.k + quad * 4
        sx_base = Int64(sx.toint()) + Int64(batch) * self.k_tiles * 512
        sw_base = (
            Int64(sw.toint())
            + Int64(batch) * ((self.n + 127) // 128) * self.k_tiles * 512
        )
        acc = cute.make_rmem_tensor((8,), Float32)
        acc.fill(0.0)

        for step in cutlass.range(self.steps, unroll=2):
            kb = (step * self.warps + warp) * 2
            if kb < self.k_tiles:
                # On an odd tail, duplicate the last valid load and omit
                # the second set of MMAs. All warp collectives stay uniform.
                wk = cutlass.min(kb + lane // 16, self.k_tiles - 1)
                words = self._load_weights(w_base + Int64(wk) * 96)
                # Quad lanes 0/1 supply the two feature scales for the
                # first K128 tile, lanes 2/3 for the second. Each word
                # contains four consecutive scale bytes selected by bid.
                sk = cutlass.min(kb + quad // 2, self.k_tiles - 1)
                feature = first + group + (quad % 2) * 8
                ws = ld_global_nc_u32(
                    sw_base + mxfp6_swizzled_scale_offset(feature, sk * 4, self.k_tiles)
                )
                xs = ld_global_nc_u32(sx_base + Int64(sk) * 512 + token * 16)
                self._stage(words, dst)
                cute.arch.sync_warp()
                for half in cutlass.range_constexpr(2):
                    if kb + half < self.k_tiles:
                        for i in cutlass.range_constexpr(4):
                            # x4 row providers are features 0:8, 8:16
                            # for K0:16, then the same for K16:32.
                            addr = stage + half * 2048 + i * 512 + lane * 16
                            a0, a1, a2, a3 = _ldmatrix_fp6(addr)
                            xp = x_base + Int64(kb + half) * 128 + i * 32
                            # Interleave two independent MMA dependency chains.
                            off = (i % 2) * 4
                            acc[off + 0], acc[off + 1], acc[off + 2], acc[off + 3] = (
                                mxfp6_mma_m16n8k32_f32_e2m3_e4m3(
                                    acc[off + 0],
                                    acc[off + 1],
                                    acc[off + 2],
                                    acc[off + 3],
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    ld_global_nc_u32(xp),
                                    ld_global_nc_u32(xp + 16),
                                    ws,
                                    xs,
                                    bid_a=i,
                                    tid_a=half,
                                    bid_b=i,
                                    tid_b=2 * half,
                                )
                            )
                cute.arch.sync_warp()

        for i in cutlass.range_constexpr(4):
            acc[i] = acc[i] + acc[4 + i]

        # Reuse each warp's own staging area. Warp zero keeps its partial
        # in registers and folds the others in a fixed order.
        if cutlass.const_expr(self.warps > 1):
            if warp != 0:
                st_shared_v4_f32(stage + lane * 16, acc[0], acc[1], acc[2], acc[3])
            cute.arch.sync_threads()
        if warp == 0:
            for other in cutlass.range_constexpr(1, self.warps):
                part = ld_shared_v4_f32(base + other * _WARP_BYTES + lane * 16)
                for i in cutlass.range_constexpr(4):
                    acc[i] = acc[i] + part[i]
            self._store(output, acc, batch, first, rows, group, quad)


def _pointers(addresses):
    return tuple(
        make_ptr(dtype, addr, cutlass.AddressSpace.gmem, assumed_align=alignment)
        for addr, dtype, alignment in zip(
            addresses,
            (Uint8, Uint8, Uint8, Uint8, BFloat16),
            (16, 4, 16, 4, 16),
            strict=True,
        )
    )


@program_cache(scope="preparation")
def compile_mxfp6_gemv(ordinal: int, n: int, k: int, batch: int):
    def compile_one(aligned32):
        return b12x_compile(
            MXFP6MultiRowTCGemv(n, k, batch, aligned32=aligned32),
            *_pointers((32,) * 5),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.mxfp6.gemv", 1, (n, k, batch, aligned32)
            ),
        )

    with torch.cuda.device(ordinal):
        wide = compile_one(True)
        narrow = compile_one(False)

    def run(x, sx, w, sw, output, stream):
        program = wide if w.data_ptr() % 32 == 0 else narrow
        pointers = _pointers(t.data_ptr() for t in (x, sx, w, sw, output))
        run_compiled(
            program,
            (
                *pointers,
                Int32(x.shape[0]),
                cuda_stream_from_int_or_current(stream, x.device),
            ),
        )
        return output

    return attach_programs(run, wide, narrow)
