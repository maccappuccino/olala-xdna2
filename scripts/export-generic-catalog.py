"""Export the CPU-only view of the GGUF catalogue for the generic bundle."""

import json
from pathlib import Path
import sys


def main():
    source, output = map(Path, sys.argv[1:])
    catalog = json.loads(source.read_text())
    for model in catalog["models"]:
        generic_evidence = model.pop("generic_cpu_evidence", None)
        model.pop("npu_profiles", None)
        if model["compatibility"]["cpu"] == "validated":
            model.pop("evidence", None)
            model.pop("note", None)
            model["compatibility"]["cpu"] = "validated" if generic_evidence else "unverified"
            model["status"] = "validated" if generic_evidence else "experimental"
        if generic_evidence:
            model["evidence"] = generic_evidence
        model["compatibility"]["hybrid"] = "unsupported"
    output.write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    main()
