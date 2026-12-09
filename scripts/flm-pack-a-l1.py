"""Experimental FastFlowLM fused-kernel source override for resident BFP16 A."""
from contextlib import contextmanager
from hashlib import sha256
from inspect import getsource
import re
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch


@contextmanager
def packed_a_source(directory: Path, *, dma_only=False, linear_output=False, linear_input=False, resident_m=None, resident_c_depth=2, split_drain=0, omit_operand=None, coalesced_drain=False, lane_major=False, coalesced_weights=False, identity_epilogue=False, fill_epilogue=False, raw_blocks=False, native_a=False, pair_streams=False, grouped_banks=False):
    from aie.iron.kernels import fused
    from iron.operators.flm.gemm import op

    if omit_operand is not None and (omit_operand not in {"a", "b", "ab"} or not (dma_only and resident_m)):
        raise ValueError("An operand can be removed only from a resident diagnostic without MAC")
    if native_a and (not resident_m or linear_input):
        raise ValueError("Native A requires the resident path")
    if pair_streams and not native_a:
        raise ValueError("Pair streams require native A")
    if grouped_banks and not (resident_m == 512 and pair_streams and not coalesced_weights):
        raise ValueError("Grouped B banks require two-stream resident N64 and one Shim transfer per group")
    official = fused._kernel_source("fused/fused_mm_tile.cc")
    directory.mkdir(parents=True, exist_ok=True)
    header = official.with_name("mm_fused_mmul.h")
    source = header.read_text()
    start = source.index("// B is streamed, not pointer-indexed:")
    end = source.index("#elif", start)
    body = source[start:end]

    def replace(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise ValueError(f"Unexpected FastFlow SDK source around {old!r}")
        body = body.replace(old, new)

    replace(
        """    AIE_LOOP_MAX_ITERATION_COUNT(colB / 2)
    for (unsigned j = 0; j < colB; j += 2) {
      const bfloat16 *__restrict pA1 = pA_cur;
      const bfloat16 *__restrict pA2 = pA_cur + colA * sizeA;""",
        """    // Keep a converted row pair in L1 across all N microtiles.
    constexpr unsigned rowBytes = colA * (sizeA + sizeA / 8);
    alignas(32) unsigned char packedA[2 * rowBytes];
    auto * packed0 = reinterpret_cast<bfp16ebs8 *>(packedA);
    auto * packed1 = reinterpret_cast<bfp16ebs8 *>(packedA + rowBytes);
    {
      aie::block_vector_output_buffer_stream<bfp16ebs8, sizeA> out0(packed0);
      aie::block_vector_output_buffer_stream<bfp16ebs8, sizeA> out1(packed1);
      for (unsigned i = 0; i < colA; ++i) {
        const auto a0 = aie::load_v<sizeA>(pA_cur + i * sizeA);
        const auto a1 = aie::load_v<sizeA>(pA_cur + (colA + i) * sizeA);
        aie::accum<accfloat, sizeA> accA0;
        accA0 = a0;
        aie::accum<accfloat, sizeA> accA1;
        accA1 = mul_elem_64(a1, concat(broadcast_one_to_v32bfloat16(),
                                     broadcast_one_to_v32bfloat16()));
        out0 << accA0.template to_vector<bfp16ebs8>();
        out1 << accA1.template to_vector<bfp16ebs8>();
      }
    }

    AIE_LOOP_MAX_ITERATION_COUNT(colB / 2)
    for (unsigned j = 0; j < colB; j += 2) {
      aie::block_vector_input_buffer_stream<bfp16ebs8, sizeA> in0(packed0);
      aie::block_vector_input_buffer_stream<bfp16ebs8, sizeA> in1(packed1);""",
    )
    first = body.index("      aie::vector<bfloat16, sizeA> A0;")
    last = body.index("        aie::block_vector<bfp16ebs8, sizeB> B0", first)
    body = body[:first] + """      AIE_LOOP_MAX_ITERATION_COUNT(colA)
      for (unsigned i = 0; i < colA; i++) {
        const auto A0 = in0.pop();
        const auto A1 = in1.pop();
""" + body[last:]
    for accumulator, operand in (("accA0", "A0"), ("accA1", "A1")):
        body = body.replace(f"{accumulator}.template to_vector<bfp16ebs8>(), B", f"{operand}, B")
    if native_a:
        body = source[start:end]
        replace("const bfloat16 *__restrict pA,", "const bfp16ebs8 *__restrict pA,")
        replace("    const bfloat16 *__restrict pA_cur = pA + (z >> 1) * (2 * r * colA * s);\n", "")
        replace(
            """      const bfloat16 *__restrict pA1 = pA_cur;
      const bfloat16 *__restrict pA2 = pA_cur + colA * sizeA;""",
            """      aie::block_vector_input_buffer_stream<bfp16ebs8, sizeA> pA1(pA);
      aie::block_vector_input_buffer_stream<bfp16ebs8, sizeA> pA2(pA);
      pA1.seek(z * colA);
      pA2.seek((z + 1) * colA);""",
        )
        first = body.index("      aie::vector<bfloat16, sizeA> A0;")
        last = body.index("      AIE_LOOP_MAX_ITERATION_COUNT(colA)", first)
        body = body[:first] + body[last:]
        first = body.index("        // One conversion per A operand")
        last = body.index("        aie::block_vector<bfp16ebs8, sizeB> B0", first)
        body = body[:first] + "        const auto A0 = pA1.pop();\n        const auto A1 = pA2.pop();\n" + body[last:]
        for accumulator, operand in (("accA0", "A0"), ("accA1", "A1")):
            body = body.replace(f"{accumulator}.template to_vector<bfp16ebs8>(), B", f"{operand}, B")
        if pair_streams:
            for operand, dimension in (("A", "z"), ("B", "j")):
                replace(
                    f"""      aie::block_vector_input_buffer_stream<bfp16ebs8, size{operand}> p{operand}2(p{operand});
      p{operand}1.seek({dimension} * colA);
      p{operand}2.seek(({dimension} + 1) * colA);
""", f"      p{operand}1.seek({dimension} * colA);\n",
                )
                replace(f"p{operand}2.pop()", f"p{operand}1.pop()")
        if dma_only:
            opening = body.index(" {") + 2
            body = body[:opening] + "\n  (void)pA; (void)pB; (void)pC;\n}\n\n"
        variant = source[:start] + body + source[end:]
    elif dma_only:
        original = source[start:end]
        opening = original.index(" {") + 2
        variant = source[:start] + original[:opening] + "\n  (void)pA; (void)pB; (void)pC;\n}\n\n" + source[end:]
    elif linear_output or linear_input or resident_m:
        variant = source
    else:
        variant = source[:start] + body + source[end:]
    def resolve_includes(source):
        return re.sub(r'#include "(\.\./[^"]+)"',
                      lambda m: f'#include "{(official.parent / m[1]).resolve()}"', source)

    (directory / header.name).write_text(resolve_includes(variant))
    driver = official.with_name("mm_fused.h").read_text()
    if native_a:
        old = "      a_buf, b_buf, y_acc + band * (MA * N));"
        if driver.count(old) != 1:
            raise ValueError("Unexpected FastFlow k_step signature")
        driver = driver.replace(old, "      reinterpret_cast<const bfp16ebs8 *>(a_buf),"
                                " b_buf, y_acc + band * (MA * N));")
    if fill_epilogue:
        if not dma_only:
            raise ValueError("Constant output is only valid for a diagnostic without MAC")
        start = driver.index("  // The store is a conversion,", driver.index("void mm_fused_epilogue_chunk("))
        end = driver.index("\n}", start)
        driver = driver[:start] + """  (void)y_acc; (void)outer; (void)half; (void)mode;
  (void)clamp_min_bits; (void)clamp_max_bits;
  const auto zero = aie::zeros<bfloat16, 32>();
  for (int j = 0; j < CHUNK; j += 32) {
    aie::store_v(y_out + j, zero);
  }""" + driver[end:]
    if identity_epilogue:
        base = driver.index("static inline void epilogue_body(")
        start = driver.index("  aie::accum<accfloat, W> bound;", base)
        end = driver.index("  if constexpr (batched)", start)
        driver = driver[:start] + "  (void)clamp_min; (void)clamp_max;\n\n" + driver[end:]
        for old, new in (
            ("aie::max(aie::min(aie::concat(top, bottom), hi), lo)", "aie::concat(top, bottom)"),
            ("aie::max(aie::min(y[k], hi), lo)", "y[k]"),
            ("aie::max(aie::min(top, hi), lo)", "top"),
            ("aie::max(aie::min(bottom, hi), lo)", "bottom"),
            ("aie::max(aie::min(epilogue_vec<MODE>(aie::load_v<V>(src)), hi), lo)",
             "epilogue_vec<MODE>(aie::load_v<V>(src))"),
        ):
            if driver.count(old) != 1:
                raise ValueError(f"Unexpected FastFlow epilogue around {old!r}")
            driver = driver.replace(old, new)
        start = driver.index("  switch (mode)", driver.index("inline void epilogue_chunk("))
        end = driver.index("  if constexpr (step_markers)", start)
        driver = driver[:start] + """  (void)mode;
  epilogue_body<0>(y_out, src, clamp_min, clamp_max);
""" + driver[end:]
    (directory / "mm_fused.h").write_text(resolve_includes(driver))
    sequence = op.ProjectionGEMM.sequence
    sequence_source = ""
    if linear_input or linear_output or resident_m:
        sequence_source = dedent(getsource(sequence))
    if linear_output and not split_drain:
        original_shape = "(JOINS, n_units * M_CHUNK, HALF * M_TILE, N // N_TILE, N_TILE)"
        original_tap = "C[half, row_blocks, :, mega_col * COLS + c]"
        if sequence_source.count(original_shape) != 1 or sequence_source.count(original_tap) != 1:
            raise ValueError("Unexpected FastFlow output layout")
        sequence_source = sequence_source.replace(
            original_shape, "(JOINS, N // N_TILE, n_units * M_CHUNK, HALF * M_TILE, N_TILE)"
        ).replace(original_tap, "C[half, mega_col * COLS + c, row_blocks]")
    if linear_input:
        original_shape = "(JOINS, n_units, M_CHUNK, HALF, M_TILE, k_iters, K_TILE)"
        original_tap = """half, p = divmod(r, HALF)
        rows = A[half, slab.first : slab.first + slab.units, :, p]
        return rows.permute((0, 3, 1, 2, 4))"""
        if sequence_source.count(original_shape) != 1 or sequence_source.count(original_tap) != 1:
            raise ValueError("Unexpected FastFlow input layout")
        sequence_source = sequence_source.replace(
            original_shape, "(ROWS, n_units, k_iters, M_CHUNK, M_TILE, K_TILE)"
        ).replace(original_tap, "return A[r, slab.first : slab.first + slab.units]")
    build = op.ProjectionGEMM.build
    build_source = ""
    if resident_m:
        build_source = dedent(getsource(build))
        edits = {
            "mt_a_ty = self.A.obj_type": "mt_a_ty = np.ndarray[(OLALA_REPLAY_K * OLALA_REPLAY_M // ROWS,), bf16_ty]",
            "of_c = ObjectFifo(mt_out_ty, depth=C_DEPTH)": f"of_c = ObjectFifo(mt_out_ty, depth={resident_c_depth})",
            "of_a_in = ObjectFifo(mt_a_ty, depth=A_DEPTH)": "of_a_in = ObjectFifo(mt_a_ty, depth=1)",
            "of_a_in.cons(from_stream=a_recv_dims).forward(": "of_a_in.cons().forward(",
            "to_stream=a_send_dims,": "repeat_count=ceildiv(OLALA_REPLAY_N, self.tile_n * COLS),",
        }
        if native_a:
            edits["mt_a_ty = self.A.obj_type"] = (
                "mt_a_ty = np.ndarray[(OLALA_REPLAY_K * OLALA_REPLAY_M // ROWS // bfp.BLOCK,), b_elem_ty]"
            )
            edits["ct_a_obj_ty = np.ndarray[(CT_A_OBJ,), bf16_ty]"] = (
                "ct_a_obj_ty = np.ndarray[(CT_A_OBJ // bfp.BLOCK,), b_elem_ty]"
            )
        if split_drain:
            edits.update({
                "mt_out_ty = self.C.obj_type": f"mt_out_ty = np.ndarray[(self.c_l2 // {split_drain},), bf16_ty]",
                "TensorAccessPattern.full((M_TILE, N_TILE)).tile((R, T))":
                    f"TensorAccessPattern.full((M_TILE // {split_drain}, N_TILE)).tile((R, T))",
                "[C_SLICE_LEN * p for p in range(HALF)]":
                    f"[(C_SLICE_LEN // {split_drain}) * p for p in range(HALF)]",
            })
        if raw_blocks:
            if not (split_drain and linear_output and coalesced_drain and not lane_major):
                raise ValueError("Raw blocks require coalesced group-major segmented output")
            edits["from_stream=[gather_dims] * HALF,"] = ""
        for old, new in edits.items():
            if build_source.count(old) != 1:
                raise ValueError(f"Unexpected FastFlow resident input build around {old!r}")
            build_source = build_source.replace(old, new)
        if omit_operand is not None and "a" in omit_operand:
            build_source = build_source.replace(
                "repeat_count=ceildiv(OLALA_REPLAY_N, self.tile_n * COLS),",
                "repeat_count=2,",
            ).replace("for band in range(RHO):", "for band in range(0):")
            loop = "        for _ in range_(n_work):"
            if build_source.count(loop) != 1:
                raise ValueError("Unexpected FastFlow column loop")
            build_source = build_source.replace(
                loop,
                """        for _ in range_(2 * n_live * n_k_iters * B_ITERS * M_CHUNK * RHO):
            a = a_h.acquire(1)
            kstep_k(a, b_bufs[0], accs[0], 0)
            a_h.release(1)

        for _ in range_(n_work):""",
            )
            build_source = build_source.replace("for _ in range(M_CHUNK * RHO):", "for _ in range(0):")
        if omit_operand is not None and "b" in omit_operand:
            build_source = build_source.replace("b_cons.acquire(1)", "pass").replace("b_prod.release(1)", "pass")
        namespace = {}
        build_globals = {**op.__dict__, "OLALA_REPLAY_K": 1536, "OLALA_REPLAY_N": 7680,
                         "OLALA_REPLAY_M": resident_m}
        exec(compile(build_source, build.__code__.co_filename, "exec"), build_globals, namespace)
        build = namespace["build"]
        original_leg = "a_legs = [(a_tap(r, slab), None) for r in range(ROWS)]"
        original_fill = "for r, (tap, offset) in enumerate(a_legs):"
        if sequence_source.count(original_leg) != 1 or sequence_source.count(original_fill) != 1:
            raise ValueError("Unexpected FastFlow resident input sequence")
        sequence_source = sequence_source.replace(
            original_leg, """lanes = TensorAccessPattern.full((ROWS, M * K // ROWS))
            a_legs = [(lanes[r], None) for r in range(ROWS)]"""
        ).replace(original_fill, "for r, (tap, offset) in enumerate(a_legs if bi == 0 else ()):")
        if native_a:
            sequence_source = sequence_source.replace(
                "lanes = TensorAccessPattern.full((ROWS, M * K // ROWS))",
                "lanes = TensorAccessPattern.full((ROWS, M * K // ROWS // bfp.BLOCK))",
            )
    if omit_operand is not None and "b" in omit_operand:
        sequence_source = sequence_source.replace(
            "per_call = bounded and not slab.b_resident",
            "return\n            per_call = bounded and not slab.b_resident",
        )
        sequence_source = sequence_source.replace(
            "for c in range(active_cols):\n                self.B.fill(",
            "for c in range(0):\n                self.B.fill(",
        )
    if split_drain:
        shape = "(JOINS, n_units * M_CHUNK, HALF * M_TILE, N // N_TILE, N_TILE)"
        tap = "C[half, row_blocks, :, mega_col * COLS + c]"
        if sequence_source.count(shape) != 1 or sequence_source.count(tap) != 1:
            raise ValueError("Unexpected FastFlow segmented drain layout")
        if linear_output:
            output_shape = (f"(JOINS, N // N_TILE, n_units * M_CHUNK, {split_drain}, "
                            f"HALF, M_TILE // {split_drain}, N_TILE)")
            output_tap = "C[half, mega_col * COLS + c, row_blocks]"
        else:
            output_shape = (f"(JOINS, n_units * M_CHUNK, HALF, {split_drain}, "
                            f"M_TILE // {split_drain}, N // N_TILE, N_TILE)")
            output_tap = "C[half, row_blocks, :, :, :, mega_col * COLS + c].permute((0, 2, 1, 3, 4))"
        sequence_source = sequence_source.replace(shape, output_shape).replace(tap, output_tap)
    if coalesced_drain:
        if not (split_drain and linear_output):
            raise ValueError("Coalesced drain requires linear segmented output")
        old_start = "last_c = []"
        if sequence_source.count(old_start) != 1:
            raise ValueError("Unexpected FastFlow output task list")
        sequence_source = sequence_source.replace(old_start, """last_c = []
        row_blocks = slice(slab.first * M_CHUNK, (slab.first + slab.units) * M_CHUNK)
        for c in range(COLS):
            if n_work(c):
                for half in range(JOINS):
                    tap = C[half, c::COLS, row_blocks]
                    last_c.append(self.C.drain(tap, lane=c * JOINS + half, wait=True, managed=False))""")
        if lane_major:
            sequence_source = sequence_source.replace(
                output_shape,
                output_shape.replace("N // N_TILE,", "COLS, N // N_TILE // COLS,"),
            ).replace("tap = C[half, c::COLS, row_blocks]", "tap = C[half, c, :, row_blocks]")
        start = sequence_source.index("            for c in range(active_cols):\n                last =")
        end = sequence_source.index("        for task in last_c:", start)
        sequence_source = sequence_source[:start] + sequence_source[end:]
    if coalesced_weights:
        if not (coalesced_drain and resident_m):
            raise ValueError("Grouped B transfers require resident A and grouped C")
        b_fill = "for c in range(active_cols):\n                self.B.fill("
        b_tap = "b_tap(mega_col, c, slab),"
        if sequence_source.count(b_fill) != 1 or sequence_source.count(b_tap) != 1:
            raise ValueError("Unexpected FastFlow B transfer loop")
        sequence_source = sequence_source.replace(
            b_fill, "for c in range(COLS if bi == 0 else 0):\n                self.B.fill("
        ).replace(b_tap, "B[c::COLS],")
    if grouped_banks:
        sequence_source = grouped_bank_sequence(sequence_source)
    if sequence_source:
        namespace = {}
        exec(compile(sequence_source, sequence.__code__.co_filename, "exec"), op.__dict__, namespace)
        sequence = namespace["sequence"]
    geometry = f"{resident_m}:{resident_c_depth}" if resident_m else ""
    if native_a:
        geometry += sha256(driver.encode()).hexdigest()
    if identity_epilogue or fill_epilogue:
        geometry += sha256(driver.encode()).hexdigest()
    digest = sha256((variant + sequence_source + build_source + geometry).encode()).hexdigest()
    (directory / official.name).write_text(official.read_text() + f"\n// packed A variant {digest}\n")
    config = op.ProjectionGEMM.config_name.fget
    design_key = op.ProjectionGEMM.design_key
    reference_shape = op.ProjectionGEMM._reference_shape
    slots = op.ProjectionGEMM._b_slots
    operator_type = op.ProjectionGEMM
    if resident_m:
        reference_shape = property(lambda instance: (instance.M, instance.K, instance.N))

        def resident_slots(instance):
            memtile_bytes = op.get_target_model(instance.dev.resolve()).get_mem_tile_size()
            c_bytes = resident_c_depth * op.M_TILE * instance.tile_n * instance.rows * 2
            if split_drain:
                c_bytes //= split_drain
            a_values = 1536 * resident_m // instance.rows
            a_bytes = a_values // op.bfp.BLOCK * op.bfp.BLOCK_BYTES if native_a else a_values * 2
            reserved = a_bytes + c_bytes
            slot_bytes = op._b_bytes(instance.k_tile * instance.tile_n, instance.bfp16_b)
            cap = (2 if grouped_banks else 1) * 1536 // instance.k_tile if native_a else op.B_MAX_SLOTS
            return min(cap, (memtile_bytes - reserved) // slot_bytes)

        slots = property(resident_slots)

    if native_a:
        from aie.utils.compile.jit.params import param
        import numpy as np

        class NativeAProjection(op.ProjectionGEMM):
            packed_a_blocks: int = param(derive=lambda op: op.M * op.K // 8, repr=False)
            A = op.In(packed_a_blocks, dtype=op.v8bfp16ebs8, obj_shape=(packed_a_blocks,),
                      per=(op.ProjectionGEMM.rows,), depth=op.A_DEPTH)

            def kernel(self, tile_n, k_tile, ct_k, band_m, bfp16_b, emulate):
                if not (bfp16_b and emulate):
                    raise ValueError("Native A requires AIE2P scale-eight operands")
                kernel = super().kernel(tile_n, k_tile, ct_k, band_m, bfp16_b, emulate)
                acc = np.ndarray[(op.M_TILE * tile_n,), np.dtype[np.float32]]
                block_type = np.dtype[op.v8bfp16ebs8]
                a_chunk = np.ndarray[(band_m * ct_k // 8,), block_type]
                b_chunk = np.ndarray[(tile_n * ct_k // 8,), block_type]
                kernel.mm_fused_k_step = kernel.object_file.bind(
                    "mm_fused_k_step", [a_chunk, b_chunk, acc, np.int32],
                )
                return kernel

        operator_type = NativeAProjection

    def variant_key(instance):
        operator, parameters = design_key(instance)
        return operator, parameters + (("olala_kernel", digest),)

    with (
        patch.object(fused, "_kernel_source", return_value=directory / official.name),
        patch.object(op, "_FRAMES", {}),
        patch.object(op, "TILE_NS", (*op.TILE_NS, 48, 96) if resident_m else op.TILE_NS),
        patch.object(op.ProjectionGEMM, "sequence", sequence),
        patch.object(op.ProjectionGEMM, "build", build),
        patch.object(op.ProjectionGEMM, "_reference_shape", reference_shape),
        patch.object(op.ProjectionGEMM, "_b_slots", slots),
        patch.object(op.ProjectionGEMM, "design_key", variant_key),
        patch.object(op.ProjectionGEMM, "config_name",
                     property(lambda instance: f"{config(instance)}_{digest[:12]}")),
    ):
        yield operator_type


def grouped_bank_sequence(source):
    """Make each DMA descriptor cover a contiguous K1536 bank."""
    start = source.index("    def b_mt_task(")
    end = source.index("    C = TensorAccessPattern.full", start)
    source = source[:start] + """    def b_mt_task(c, direction, passes, slab, order):
        fill = direction == DMAChannelDir.S2MM
        flow = (pool.shim_flows if fill else pool.bcast_flows)[c]
        banks = TensorAccessPattern.full((2, k_iters * b_slot_elems))
        value = slab.b_uses if fill else 1
        chain = []
        for i in order:
            prod, cons = pool.prod[c][i], pool.cons[c][i]
            wait, post = (prod, cons) if fill else (cons, prod)
            chain.append(Bd(pool.bufs[c], tap=banks[i],
                            acquires=[Acquire(wait, value=value)], releases=[Release(post, value=value)]))
        return flow.endpoint(pool.mt_tiles[c]).task(*chain, runs=passes)

""" + source[end:]
    start = source.index("        b_mt_tasks = {}")
    end = source.index("        def set_up():", start)
    source = source[:start] + """        def start_b_pool():
            if (bounded or not slab.b_resident or slab.units != 2 or k_iters != 3
                    or rem_blocks or B_SLOTS != 2 * k_iters):
                raise ValueError("Grouped banks require two M units and complete K1536/N groups")
            pairs, tail = divmod(n_full, 2)
            for c in range(COLS):
                for direction in (DMAChannelDir.S2MM, DMAChannelDir.MM2S):
                    uses = 1 if direction == DMAChannelDir.S2MM else slab.units
                    first, second = (0,) * uses, (1,) * uses
                    b_mt_task(c, direction, pairs, slab, first + second).start()
                    if tail:
                        b_mt_task(c, direction, 1, slab, first).start()

""" + source[end:]
    edits = {
        "for i in range(slab.b_slots):\n                        pool.prod[c][i].set(slab.b_uses)":
            "for i in range(2):\n                        pool.prod[c][i].set(slab.b_uses)",
        "push_b_mt(0)": "start_b_pool()",
        "            else:\n                push_b_mt(bi)\n": "",
    }
    for old, new in edits.items():
        if source.count(old) != 1:
            raise ValueError(f"Unexpected FastFlow B bank sequence around {old!r}")
        source = source.replace(old, new)
    return source
