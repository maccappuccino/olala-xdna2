"""Dispatch three fixed Olala sequences from one resident IRON image."""

from collections import Counter
from hashlib import sha256
import json

from mamba_wo_pdi import SharedContext


class ResidentContext(SharedContext):
    def __init__(self, resources, context, bundle, trace=False):
        manifest = json.loads((bundle / "manifest.json").read_text())
        self.lanes = manifest["lanes"]
        self.waves = manifest["waves"]
        self.cycles = manifest.get("cycles", False)
        self.carry_out_stride = manifest.get("carry_out_stride", 640)
        if self.lanes not in (2, 4, 6, 8, 12) or self.waves not in (1, 2, 3, 4, 6) or 48 % (self.lanes * self.waves):
            raise ValueError("unsupported Olala resident recurrence geometry")
        if self.carry_out_stride != (1024 if self.lanes == 12 else 640):
            raise ValueError("unsupported Olala resident carry layout")
        self.same_weights = manifest["same_weights"]
        if type(self.same_weights) is not bool:
            raise ValueError("same_weights must declare the projection bundle ABI")

        self.context = context
        self.trace = trace
        self.completed = Counter()
        self.load_proof = False
        self.load_proof_explicit = False
        self.handles = {}

        def artifact(filename):
            payload = (bundle / filename).read_bytes()
            if sha256(payload).hexdigest() != manifest["sha256"][filename]:
                raise ValueError(f"{filename}: resident artifact differs from its manifest")
            return payload

        image = artifact("resident.xclbin")
        entries = {"wi": "wi.txn", "rec": "rec.txn", "wo-load": "wo.txn"}
        for tokens in manifest.get("projection_batches", ()):
            if tokens not in (256, 512):
                raise ValueError(f"{bundle}: unsupported resident projection batch {tokens}")
            entries.update({f"{role}{tokens}": f"{role}{tokens}.txn" for role in ("wi", "wo")})
        for role, filename in entries.items():
            executable = context.create_executable(image, artifact(filename), "MLIR_AIE")
            resources.callback(context.release_executable, executable)
            self.handles[role] = (executable, context.lookup_export(executable, "MLIR_AIE"))
        self.handles["prime"] = self.handles["wo-load"]

    def recurrence(self, group, *tensors, projection_binding=None):
        if projection_binding is None:
            return self.run("rec", *tensors)
        return self.run("rec", *tensors, published=(0,), first_binding=projection_binding)
