#!/usr/bin/env python3
"""Build a Wi TileControl probe from a placed Wi K256 reference graph."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess

from aie.utils import config
from aie.utils.compile.utils import cxx_core_compile_command

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work"
DEFAULT_IR = WORK / "int8-wi-bands/artifacts/abba-cursor-bands-cursor/input_with_addresses.mlir"
DEFAULT_OBJECTS = WORK / "cache/npu/9e6a18b469642ffcc633293f"
DEFAULT_AIECC = WORK / "iron/bin/aiecc"


def insert_after(text, anchor, code):
    assert text.count(anchor) == 1, anchor
    return text.replace(anchor, anchor + code, 1)


def writes(prefix, row, registers):
    return "".join(
        f"      %{prefix}_reg_{i} = arith.constant {address} : i32\n"
        f"      %{prefix}_val_{i} = arith.constant {value} : i32\n"
        f"      aiex.npu.write32(%{prefix}_reg_{i}, %{prefix}_val_{i}) "
        f"{{column = 7 : i32, row = {row} : i32}} : i32, i32\n"
        for i, (address, value) in enumerate(registers)
    )


def configure_core(text):
    registers = [(0x31500, 0), (0x31504, 0), (0x31508, 0)]
    registers += [(0x31520 + 4 * idx, 0) for idx in range(4)]
    registers += [(0x31500, 33 * 0x0101 | 37 * 0x01010000),
                  (0x31504, 26 * 0x0101 | 23 * 0x01010000)]
    text, count = re.subn(r"(    aie.runtime_sequence[^\n]*\n)",
                          lambda m: m[1] + writes("wi_core", 2, registers), text, count=1)
    assert count == 1
    core = "    %core_7_2 = aie.core(%tile_7_2) {"
    a, b = text.index(core), text.index("    %core_7_3 =")
    body = text[a:b]
    release = "      aie.use_lock(%c_7_join0__conslock0, Release, %c1_i32)"
    assert body.count(release) == 1
    body = body.replace(release, """      func.call @wi_probe_tick() : () -> ()
      %wi_last = arith.constant 29 : i32
      %wi_do_read = arith.cmpi eq, %0, %wi_last : i32
      scf.if %wi_do_read {
        func.call @wi_probe_capture(%c_7_join0__buf0) : (memref<4096xi16>) -> ()
      }
""" + release)
    body = body.replace("link_files = [", 'link_files = ["probe.o", ', 1)
    declarations = ('    func.func private @wi_probe_tick() attributes {link_with = "probe.o"}\n'
                    '    func.func private @wi_probe_capture(memref<4096xi16>) attributes {link_with = "probe.o"}\n')
    text = text[:a] + declarations + body + text[b:]
    return insert_after(text, "    %switchbox_7_2 = aie.switchbox(%tile_7_2) {\n", """      %wi_req = aie.amsel<0> (0)
      %wi_rsp = aie.amsel<1> (0)
      %wi_in = aie.masterset(TileControl : 0, %wi_req) {keep_pkt_header = true}
      %wi_out = aie.masterset(Core : 0, %wi_rsp) {keep_pkt_header = true}
      aie.packet_rules(Core : 0) {
        aie.rule(31, 9, %wi_req)
      }
      aie.packet_rules(TileControl : 0) {
        aie.rule(31, 10, %wi_rsp)
      }
""")


def configure_memtile(text):
    registers = [(0x91000, 0), (0x91004, 0), (0x91008, 0)]
    registers += [(0x91020 + 4 * idx, 0) for idx in range(4)]
    registers += [(0xA06A0, 1), (0x91080, 30), (0x94400, 35 | 5 << 8 | 39 << 16 | 5 << 24),
                  (0x94404, 1 | 1 << 8), (0x91000, 27 * 0x0101 | 159 << 16 | 5 << 24),
                  (0x91004, 9 * 0x0101 | 10 * 0x01010000), (0x94008, 159)]
    sig = re.search(r"(    aie.runtime_sequence[^\n]*?)(\) attributes [^\n]*\n)", text)
    assert sig and "memref<3932160xi16>" in sig[1], sig
    text = (text[:sig.start()] + sig[1]
            + ", %watch_request: memref<16xi32>, %watch_reply: memref<16xi32>"
            + sig[2] + writes("wi_mem", 1, registers) + text[sig.end():])
    readback = """      aiex.npu.dma_memcpy_nd(%watch_reply[0, 0, 0, 0][1, 1, 1, 5][0, 0, 0, 1]) {id = 15 : i64, issue_token = true, metadata = @watch_response} : memref<16xi32>
      aiex.npu.dma_memcpy_nd(%watch_request[0, 0, 0, 0][1, 1, 1, 2][0, 0, 0, 1]) {id = 14 : i64, metadata = @watch_request} : memref<16xi32>
      aiex.npu.dma_wait {symbol = @watch_response}
"""
    delay = writes("wi_second_read_delay", 1, [(0x94008, 0)] * 64)
    second = readback.replace("%watch_reply[0, 0, 0, 0]", "%watch_reply[0, 0, 0, 8]").replace(
        "id = 15", "id = 13").replace("id = 14", "id = 12")
    text = insert_after(text, "      aiex.dma_free_task(%19) loc(#loc103)\n", readback + delay + second)
    text = insert_after(text, "    aie.shim_dma_allocation @c_7__shim_alloc(%shim_noc_tile_7_0, S2MM, 0) loc(#loc127)\n", """    aie.shim_dma_allocation @watch_request(%shim_noc_tile_7_0, MM2S, 1)
    aie.shim_dma_allocation @watch_response(%shim_noc_tile_7_0, S2MM, 1)
""")
    text = insert_after(text, "    %shim_mux_7_0 = aie.shim_mux(%shim_noc_tile_7_0) {\n", """      aie.connect<DMA : 1, North : 7>
      aie.connect<North : 3, DMA : 1>
""")
    text = insert_after(text, "      aie.connect<North : 2, South : 2> loc(#loc127)\n", """      %watch_req = aie.amsel<0> (0)
      %watch_rsp = aie.amsel<1> (0)
      %watch_req_out = aie.masterset(North : 1, %watch_req)
      %watch_rsp_out = aie.masterset(South : 3, %watch_rsp) {keep_pkt_header = true}
      aie.packet_rules(South : 7) {
        aie.rule(31, 9, %watch_req)
      }
      aie.packet_rules(North : 3) {
        aie.rule(31, 10, %watch_rsp)
      }
""")
    return insert_after(text, "    %switchbox_7_1 = aie.switchbox(%mem_tile_7_1) {\n", """      %watch_req = aie.amsel<0> (0)
      %watch_rsp = aie.amsel<1> (0)
      %watch_req_out = aie.masterset(TileControl : 0, %watch_req) {keep_pkt_header = true}
      %watch_rsp_out = aie.masterset(South : 3, %watch_rsp)
      aie.packet_rules(South : 1) {
        aie.rule(31, 9, %watch_req)
      }
      aie.packet_rules(TileControl : 0) {
        aie.rule(31, 10, %watch_rsp)
      }
""")


def configure_boundaries(text):
    text = configure_memtile(text)
    core = "    %core_7_2 = aie.core(%tile_7_2) {"
    a, b = text.index(core), text.index("    %core_7_3 =")
    body = text[a:b]
    release = "      aie.use_lock(%c_7_join0__conslock0, Release, %c1_i32)"
    assert body.count(release) == 1
    body = body.replace(release, """      %wi_end_index = arith.constant 29 : i32
      %wi_last_part = arith.cmpi eq, %0, %wi_end_index : i32
      scf.if %wi_last_part {
        func.call @wi_probe_tick() : () -> ()
      }
""" + release)
    body = body.replace("link_files = [", 'link_files = ["probe.o", ', 1)
    declaration = '    func.func private @wi_probe_tick() attributes {link_with = "probe.o"}\n'
    return text[:a] + declaration + body + text[b:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("core", "memtile", "boundaries"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--ir", type=Path, default=DEFAULT_IR)
    parser.add_argument("--objects", type=Path, default=DEFAULT_OBJECTS)
    parser.add_argument("--aiecc", type=Path, default=DEFAULT_AIECC)
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    source_ir = args.ir.read_text()
    configure = {"core": configure_core, "memtile": configure_memtile, "boundaries": configure_boundaries}
    text = configure[args.kind](source_ir)
    (target / "aie.mlir").write_text(text)
    objects = set(re.findall(r'link_with = "([^"]+)"', text)) - {"probe.o"}
    for name in sorted(objects):
        shutil.copyfile(args.objects / name, target / name)
    if args.kind != "memtile":
        probe = ROOT / "src/aie2p-wi-counter-probe.cc"
        subprocess.run(cxx_core_compile_command(str(probe), "aie2p", str(target / "probe.o"),
                                               compile_args=["-O3"]), cwd=target, check=True)
    subprocess.run([str(args.aiecc.resolve()), "--unified", f"--peano={config.peano_install_dir()}",
                    "--fold-ddr-addr-offset=false", "--get-xclbin", "--xclbin-name=final.xclbin",
                    "--get-npu-insts", "--npu-insts-name=insts.bin", "--get-input-with-addresses",
                    f"--output-dir={target}", f"--tmpdir={target}", "aie.mlir"], cwd=target, check=True)
    files = ("aie.mlir", "final.xclbin", "insts.bin", *sorted(objects))
    manifest = {name: sha256((target / name).read_bytes()).hexdigest() for name in files}
    manifest["source_ir_sha256"] = sha256(args.ir.read_bytes()).hexdigest()
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
