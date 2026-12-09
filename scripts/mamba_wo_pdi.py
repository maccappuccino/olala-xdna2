"""AMD XDNA experimental single-context executable with standalone PDIs."""

import ctypes
import json
import struct
from collections import Counter
from time import perf_counter_ns
from types import SimpleNamespace

from aie.utils.hostruntime.hrxruntime import _bindings as hrx


TXN_HEADER = struct.Struct("<6BHII")
LOAD_PDI = struct.Struct("<BBHIQ")
LOAD_PDI_OPCODE = 8  # XAIE_IO_LOADPDI in xaie_txn.h.


class PdiRelocation(ctypes.Structure):
    _fields_ = [
        ("transaction_offset", ctypes.c_uint32),
        ("pdi_ordinal", ctypes.c_uint32),
        ("addend", ctypes.c_int64),
    ]


class Run(ctypes.Structure):
    _fields_ = [
        *hrx.HrxAmdxdnaExecutableRun._fields_,
        ("pdi_relocations", ctypes.POINTER(PdiRelocation)),
        ("pdi_relocation_count", ctypes.c_size_t),
        ("parameter_relocations", ctypes.c_void_p),
        ("parameter_relocation_count", ctypes.c_size_t),
    ]


class Params(ctypes.Structure):
    _fields_ = [
        *hrx.HrxAmdxdnaExecutableCreateParams._fields_,
        ("pdis", ctypes.POINTER(hrx.HrxConstByteSpan)),
        ("pdi_count", ctypes.c_size_t),
        ("xclbin_identities", ctypes.c_void_p),
        ("xclbin_identity_count", ctypes.c_size_t),
    ]


def load_transaction(txn, pdi_ordinal, pdi_size):
    """Prepend the public XAie_LoadPdiHdr with a relocatable address."""
    header = list(TXN_HEADER.unpack_from(txn))
    if header[-1] != len(txn) or len(txn) % 4:
        raise ValueError(f"invalid XAie transaction length {len(txn)}")
    header[-2] += 1
    header[-1] += LOAD_PDI.size
    operation = LOAD_PDI.pack(LOAD_PDI_OPCODE, 0, pdi_ordinal + 1, pdi_size, 0)
    relocation = PdiRelocation(TXN_HEADER.size + 8, pdi_ordinal, 0)
    return TXN_HEADER.pack(*header) + operation + txn[TXN_HEADER.size:], relocation


def span(payload):
    return hrx.HrxConstByteSpan(ctypes.cast(ctypes.c_char_p(payload), ctypes.c_void_p), len(payload))


def create_executable(context, image, pdis, exports, create_all=False):
    """Build one CREATE and named REUSE exports with explicit LOAD_PDI relocations.

    The first export creates the context selected by image. Other exports reuse
    it; an optional PDI ordinal names a standalone program to load first.
    """
    entries = (hrx.HrxAmdxdnaExecutableEntryPoint * len(exports))()
    xclbin = span(image)
    pdi_spans = (hrx.HrxConstByteSpan * len(pdis))(*(span(pdi) for pdi in pdis))
    live = []
    for index, (name, transaction, ordinal) in enumerate(exports):
        reloc = None
        if ordinal is not None:
            transaction, reloc = load_transaction(transaction, ordinal, len(pdis[ordinal]))
        run = Run(ctypes.sizeof(Run), int(reloc is not None), span(transaction))
        if reloc is not None:
            run.pdi_relocations = ctypes.pointer(reloc)
            run.pdi_relocation_count = 1
        entry = entries[index]
        entry.record_length = ctypes.sizeof(entry)
        name_bytes = name.encode("ascii")
        entry.name = hrx.HrxStringView(name_bytes, len(name_bytes))
        entry.context_mode = int(index != 0 and not create_all)
        entry.runs = ctypes.cast(ctypes.pointer(run), ctypes.POINTER(hrx.HrxAmdxdnaExecutableRun))
        entry.run_count = 1
        live.append((transaction, name_bytes, run, reloc))
    params = Params(ctypes.sizeof(Params), 1, 0, 0, ctypes.pointer(xclbin), 1, entries, len(entries),
                    pdi_spans, len(pdis))
    # Bind the extended record independently of the SDK Python ABI-v0 callable.
    create = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(Params),
                              ctypes.POINTER(ctypes.c_void_p))(
        ("hrx_amdxdna_executable_create", hrx.lib._cdll))
    result = ctypes.c_void_p()
    hrx._check(create(context.device, ctypes.byref(params), ctypes.byref(result)),
               "create one-context standalone PDI executable")
    return result


class SharedContext:
    """Olala's two images with one hardware-context identity and explicit transitions."""

    def __init__(self, resources, context, projection, output, recurrence, pdi_dir, trace=False,
                 load_proof=False, load_proof_explicit=False):
        image = (projection / "mamba-flm-128.xclbin").read_bytes()
        if (output / "mamba-flm-out-128.xclbin").read_bytes() != image:
            raise ValueError("Wi and Wo must use the same projection PDI")
        pdis = [(pdi_dir / f"{family}.pdi").read_bytes() for family in ("projection", "recurrence")]
        if pdis[0] == pdis[1] or pdis[0] not in image or pdis[1] not in recurrence.with_suffix(".xclbin").read_bytes():
            raise ValueError("standalone PDIs must be extracted from the paired Olala XCLBINs")
        wi = (projection / "mamba-flm-128.txn").read_bytes()
        rec = recurrence.with_suffix(".txn").read_bytes()
        wo = (output / "mamba-flm-out-128.txn").read_bytes()
        self.context = context
        self.handles = {}
        self.trace = trace
        self.load_proof = load_proof
        self.load_proof_explicit = load_proof_explicit
        self.completed = Counter()
        commands = [("wi", wi, 0), ("rec-load", rec, 1), ("wo-load", wo, 0), ("prime", wo, None)]
        if load_proof:
            header = list(TXN_HEADER.unpack_from(wo))
            header[-2:] = [0, TXN_HEADER.size]
            commands.append(("load-only", TXN_HEADER.pack(*header), 0))
        for name, txn, pdi in commands:
            # One export per executable, with byte-identical XCLBIN and CU.
            # Unlike a REUSE export, this identity resolves across submissions.
            executable = create_executable(context, image, pdis, [("MLIR_AIE", txn, pdi)])
            resources.callback(context.release_executable, executable)
            self.handles[name] = (executable, context.lookup_export(executable, "MLIR_AIE"))

    def dispatch(self, name, bindings):
        sample = self.trace and self.completed[name] < (3 if name == "rec-load" else 1)
        if sample:
            print(json.dumps({"kind": "mamba_wo_pdi_phase", "entry": name, "phase": "before_record",
                              "binding_count": len(bindings), "sequence": self.completed[name]}), flush=True)
        self.context.dispatch(*self.handles[name], bindings)
        if sample:
            print(json.dumps({"kind": "mamba_wo_pdi_phase", "entry": name, "phase": "before_sync"}), flush=True)

    def complete(self, name):
        if self.trace and self.completed[name] < (3 if name == "rec-load" else 1):
            print(json.dumps({"kind": "mamba_wo_pdi_phase", "entry": name, "phase": "complete"}), flush=True)
            self.completed[name] += 1

    def run(self, name, *tensors, published=(), first_binding=None):
        # Match the existing generic HRX path's conservative BO maintenance.
        for index, tensor in enumerate(tensors):
            if index not in published:
                tensor.to("npu")
                tensor._sync_to_device()
        bindings = [(tensor.buffer_object(), 0, tensor.nbytes_alloc()) for tensor in tensors]
        if first_binding is not None:
            bindings[0] = first_binding
        start = perf_counter_ns()
        self.dispatch(name, bindings)
        self.context.synchronize()
        stop = perf_counter_ns()
        self.complete(name)
        for tensor in tensors:
            tensor.device = "npu"
        return None, SimpleNamespace(npu_time=stop - start)

    def input(self, *tensors):
        return self.run("wi", *tensors)

    def recurrence(self, group, *tensors):
        # A plain transaction does not request the Rec PDI. It stalled after
        # a first successful Rec LOAD. Name the Rec PDI on every command;
        # the firmware can skip consecutive loads of the same ID.
        return self.run("rec-load", *tensors)
