"""Read GGUF metadata and tensor extents without loading weights."""

import math
import os
import struct
from collections import Counter

# GGML type ID -> (values per block, bytes per block), from the qualified
# fork's gguf-py/gguf/constants.py (MIT, ggml authors).
TENSOR_TYPES = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
    11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8),
    28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54),
    35: (256, 66), 39: (32, 17), 40: (64, 36), 41: (128, 18), 42: (64, 18),
}
FILE_TYPES = dict(enumerate("""
    F32 F16 Q4_0 Q4_1 - - - Q8_0 Q5_0 Q5_1 Q2_K Q3_K_S Q3_K_M Q3_K_L
    Q4_K_S Q4_K_M Q5_K_S Q5_K_M Q6_K IQ2_XXS IQ2_XS Q2_K_S IQ3_XS
    IQ3_XXS IQ1_S IQ4_NL IQ3_S IQ3_M IQ2_S IQ2_M IQ4_XS IQ1_M BF16
    - - - TQ1_0 TQ2_0 MXFP4_MOE NVFP4 Q1_0 Q2_0
""".split()))
SCALAR = dict(enumerate("BbHhIif?"))
SCALAR.update({10: "Q", 11: "q", 12: "d"})
FIELDS = {
    "general.architecture", "general.name", "general.file_type", "general.alignment",
    "general.license", "general.license.link", "general.source.url", "general.url",
    "split.no", "split.count", "split.tensors.count", "tokenizer.chat_template",
}


class Reader:
    def __init__(self, stream):
        self.stream = stream
        self.size = os.fstat(stream.fileno()).st_size
        self.endian = "<"

    def read(self, size, retain=True):
        if size > self.size - self.stream.tell():
            raise ValueError("truncated GGUF")
        if retain:
            return self.stream.read(size)
        self.stream.seek(size, os.SEEK_CUR)

    def number(self, kind):
        return struct.unpack(self.endian + kind, self.read(struct.calcsize("<" + kind)))[0]

    def string(self, retain=True):
        size = self.number("Q")
        if retain and size > 1 << 20:
            raise ValueError("GGUF metadata string exceeds 1 MiB")
        data = self.read(size, retain)
        if retain:
            return data.decode("utf-8", errors="replace")

    def value(self, kind, retain):
        if kind in SCALAR:
            if retain:
                return self.number(SCALAR[kind])
            self.read(struct.calcsize("<" + SCALAR[kind]), False)
        elif kind == 8:
            return self.string(retain)
        elif kind == 9:
            element, count = self.number("I"), self.number("Q")
            if element in SCALAR:
                self.read(count * struct.calcsize("<" + SCALAR[element]), False)
            elif element == 8 and count <= (self.size - self.stream.tell()) // 8:
                for _ in range(count):
                    self.string(False)
            else:
                raise ValueError("invalid GGUF array")
            if retain:
                raise ValueError("unexpected GGUF array in scalar metadata")
        else:
            raise ValueError(f"unknown GGUF metadata type {kind}")


def inspect(path):
    with path.open("rb") as stream:
        r = Reader(stream)
        if r.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        raw_version = r.read(4)
        version = int.from_bytes(raw_version, "little")
        if int.from_bytes(raw_version, "big") == 3:
            version, r.endian = 3, ">"
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        tensors, fields = r.number("Q"), r.number("Q")
        if tensors * 24 + fields * 13 > r.size - stream.tell():
            raise ValueError("truncated GGUF tensor/metadata table")
        metadata, keys = {}, set()
        for _ in range(fields):
            key, kind = r.string(), r.number("I")
            if key in keys:
                raise ValueError("duplicate GGUF metadata key")
            keys.add(key)
            value = r.value(kind, key in FIELDS)
            if key in FIELDS:
                expected = str if key in {
                    "general.architecture", "general.name", "general.license",
                    "general.license.link", "general.source.url", "general.url",
                    "tokenizer.chat_template",
                } else int
                if type(value) is not expected:
                    raise ValueError(f"invalid GGUF metadata type for {key}")
                metadata[key] = value

        alignment = metadata.get("general.alignment", 32)
        if alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("invalid GGUF alignment")
        padded = lambda size: (size + alignment - 1) & -alignment
        seen, types = set(), Counter()
        span = parameters = final_end = 0
        for _ in range(tensors):
            name, ndim = r.string(), r.number("I")
            if name in seen or ndim > 4:
                raise ValueError("invalid GGUF tensor name or rank")
            seen.add(name)
            shape = [r.number("q") for _ in range(ndim)] or [1]
            kind, offset = r.number("I"), r.number("Q")
            if any(d < 0 for d in shape) or kind not in TENSOR_TYPES or offset != span:
                raise ValueError("invalid GGUF tensor shape, type or offset")
            elements = math.prod(shape)
            block, width = TENSOR_TYPES[kind]
            if shape[0] % block or elements > (1 << 63) - 1:
                raise ValueError("invalid GGUF tensor block size")
            final_end = offset + elements // block * width
            span = padded(final_end)
            parameters += elements
            types[kind] += 1
        if not tensors and not (metadata.get("split.count", 1) > 1 and metadata.get("split.no") == 0):
            raise ValueError("GGUF has no model tensors")
        if tensors and padded(stream.tell()) + final_end > r.size:
            raise ValueError("truncated GGUF tensor data")

    file_type = metadata.get("general.file_type")
    quant = FILE_TYPES.get(file_type)
    template = metadata.get("tokenizer.chat_template", "")
    return {
        "architecture": metadata.get("general.architecture"),
        "name": metadata.get("general.name"),
        "quantization": quant if quant not in (None, "-") else None,
        "file_type_id": file_type,
        "tensor_types": dict(types),
        "parameters": parameters, "tensors": tensors, "bytes": r.size,
        "gguf_version": version, "byte_order": "little" if r.endian == "<" else "big",
        "license": metadata.get("general.license"),
        "license_url": metadata.get("general.license.link"),
        "source": metadata.get("general.source.url") or metadata.get("general.url"),
        "shard": metadata.get("split.no", 0), "shards": metadata.get("split.count", 1),
        "split_tensors": metadata.get("split.tensors.count"),
        "reasoning_effort": "reasoning_effort" in template,
        "thinking_toggle": "enable_thinking" in template,
    }
