"""Black-box model tests using the installed command and a loopback HTTP server."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch


COMMAND = Path(sys.argv.pop(1)).absolute()
WORKSPACE = Path(sys.argv.pop(1)).absolute()


def gguf(tag=0, shard=None, endian="<"):
    def pack(layout, *args):
        return struct.pack(endian + layout, *args)

    def string(text):
        text = text.encode()
        return pack("Q", len(text)) + text

    metadata = {}
    if shard in (None, 0):
        metadata = {"general.architecture": (8, "qwen3"), "general.file_type": (4, 7)}
    if shard is not None:
        metadata.update({"split.no": (2, shard), "split.count": (2, 2), "split.tensors.count": (5, 1)})
    tensors = 0 if shard == 0 else 1
    header = b"GGUF" + pack("IQQ", 3, tensors, len(metadata))
    for k, (kind, v) in metadata.items():
        header += string(k) + pack("I", kind) + (string(v) if kind == 8 else pack({2: "H", 4: "I", 5: "i"}[kind], v))
    if not tensors:
        return header
    header += string("token_embd.weight") + pack("IqIQ", 1, 32, 8, 0)
    return header + bytes(-len(header) % 32) + bytes([tag]) * 34


class ModelManager(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=WORKSPACE)
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.env = dict(os.environ, XDG_DATA_HOME=str(self.work), NO_PROXY="127.0.0.1")
        self.store = self.work / "llama-xdna2/models"

    def call(self, *args, success=True, input_text="", catalog=None):
        command = [COMMAND, "model"]
        if catalog:
            command.extend(["--catalog", catalog])
        result = subprocess.run([*command, *args], env=self.env, cwd=self.work,
                                input=input_text, text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def info(self, model):
        return json.loads(self.call("info", model))

    def test_disk_preflight(self):
        manager_dir = COMMAND.resolve().parent.parent / "share/llama-xdna2"
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(manager_dir))
        self.addCleanup(sys.path.remove, str(manager_dir))
        import llama_xdna2_models as models
        part = self.work / "download.part"
        with patch.object(models.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaisesRegex(models.ModelError, "insufficient disk space"):
                models.download({"bytes": 2}, part)
        self.assertFalse(part.exists())

    def test_catalog_and_local_models(self):
        self.assertIn("recommended", self.call("search", "olala"))
        self.assertIn("unsupported", self.call("search", "Q4"))
        self.assertNotIn("Olala", self.call("search", "falcon"))
        self.assertEqual(self.info("olala")["compatibility"], {"cpu": "validated", "hybrid": "validated"})
        self.assertEqual(self.info("qwen3")["compatibility"], {"cpu": "validated", "hybrid": "validated"})
        ministral8b = self.info("ministral-3:8b-Q8_0")
        ministral3b = self.info("ministral-3:3b-Q8_0")
        self.assertEqual(ministral8b["compatibility"], {"cpu": "validated", "hybrid": "validated"})
        self.assertEqual(ministral3b["compatibility"], {"cpu": "unverified", "hybrid": "unsupported"})
        self.assertNotEqual(ministral8b["sha256"], ministral3b["sha256"])
        self.assertIn("unknown model", self.call("info", "unknown", success=False))
        self.assertIn("ambiguous", self.call("pull", "falcon-h1r", success=False))
        self.assertIn("no verified download", self.call("pull", "olala", "--quantization", "Q4_K_M", "--yes", success=False))
        self.assertIn("MODEL", self.call("list"))
        file = self.work / "local.gguf"
        file.write_bytes(gguf(1))
        self.call("import", file)
        info = self.info("local:local")
        self.assertEqual(info["parameters"], 32)
        self.assertEqual(info["compatibility"], {"cpu": "unverified", "hybrid": "unverified"})
        self.assertEqual(info["sha256"], hashlib.sha256(file.read_bytes()).hexdigest())
        self.call("import", file, "--name", "extra")
        file.write_bytes(gguf(2))
        self.assertIn("already refers", self.call("import", file, "--name", "extra", success=False))
        self.assertIn("cancelled", self.call("remove", "extra", input_text="n\n", success=False))
        self.call("remove", "extra", input_text="y\n")
        self.assertTrue(Path(info["path"]).is_file())
        Path(info["path"]).write_bytes(gguf(3))
        self.assertEqual(self.info("local:local")["state"], "integrity check failed")
        self.call("remove", "local:local", "--yes")
        self.assertFalse(Path(info["path"]).exists())
        self.assertEqual(file.read_bytes(), gguf(2))
        file.write_bytes(b"not a gguf")
        self.assertIn("not a GGUF", self.call("import", file, success=False))
        file.write_bytes(gguf()[:-1])
        self.assertIn("truncated", self.call("import", file, success=False))

    def test_split_and_big_endian_import(self):
        first = self.work / "split-00001-of-00002.gguf"
        second = self.work / "split-00002-of-00002.gguf"
        first.write_bytes(gguf(shard=0))
        self.assertIn("No such file", self.call("import", first, success=False))
        second.write_bytes(gguf(shard=1))
        self.call("import", second, "--name", "split")
        info = self.info("split")
        self.assertEqual(info["parameters"], 32)
        self.assertEqual(len(info["files"]), 2)
        self.assertTrue(Path(info["path"]).name.endswith("00001-of-00002.gguf"))
        big = self.work / "big.gguf"
        big.write_bytes(gguf(endian=">"))
        self.call("import", big)
        self.assertEqual(self.info("local:big")["byte_order"], "big")

    def test_http_interruption_bad_range_restart_and_checksum(self):
        body = gguf(87)
        sha = hashlib.sha256(body).hexdigest()
        state = {"mode": "short", "ranges": []}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                requested = self.headers.get("Range")
                state["ranges"].append(requested)
                mode = state["mode"]
                if requested and mode != "ignore":
                    offset = int(requested.removeprefix("bytes=").removesuffix("-"))
                    self.send_response(206)
                    start = offset + 1 if mode == "bad-range" else offset
                    self.send_header("Content-Range", f"bytes {start}-{len(body)-1}/{len(body)}")
                    payload = body[offset:]
                else:
                    self.send_response(200)
                    payload = gguf(88) if mode == "wrong-hash" else body
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if mode == "short":
                    self.wfile.write(payload[:41])
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_WR)
                else:
                    self.wfile.write(payload)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        entry = {
            "id": "test:Q8_0", "architecture": "qwen3", "quantization": "Q8_0",
            "source": "synthetic fixture", "revision": "test", "license": "test",
            "sha256": sha, "bytes": len(body), "url": f"http://127.0.0.1:{server.server_port}/model.gguf",
            "status": "optimized", "compatibility": {"cpu": "validated", "hybrid": "validated"},
        }
        catalog = self.work / "catalog.json"
        catalog.write_text(json.dumps({"schema": 1, "models": [entry]}))
        part = self.store / "partial" / (sha + ".part")
        self.assertIn("cancelled", self.call("pull", "test:Q8_0", success=False, catalog=catalog))
        self.assertFalse(state["ranges"])
        self.assertIn("interrupted", self.call("pull", "test:Q8_0", "--yes", success=False, catalog=catalog))
        self.assertEqual(part.read_bytes(), body[:41])
        self.assertNotIn("test:Q8_0", self.call("list"))
        state["mode"] = "bad-range"
        self.assertIn("invalid Content-Range", self.call("pull", "test:Q8_0", "--yes", success=False, catalog=catalog))
        self.assertEqual(part.read_bytes(), body[:41])
        state["mode"] = "continue"
        self.assertIn("Resuming 41/", self.call("pull", "test:Q8_0", "--yes", catalog=catalog))
        self.assertEqual(state["ranges"][-1], "bytes=41-")
        self.assertFalse(part.exists())
        self.assertIn("Already installed", self.call("pull", "test:Q8_0", catalog=catalog))
        self.assertEqual(len(state["ranges"]), 3)
        info = json.loads(self.call("info", "test:Q8_0", catalog=catalog))
        self.assertEqual(info["compatibility"], {"cpu": "unverified", "hybrid": "unverified"})
        self.call("remove", "test:Q8_0", "--yes")
        part.write_bytes(body[:41])
        state["mode"] = "ignore"
        self.assertIn("Downloading 0/", self.call("pull", "test:Q8_0", "--yes", catalog=catalog))
        self.assertEqual(state["ranges"][-1], "bytes=41-")
        self.call("remove", "test:Q8_0", "--yes")
        state["mode"] = "wrong-hash"
        self.assertIn("SHA-256 mismatch", self.call("pull", "test:Q8_0", "--yes", success=False, catalog=catalog))
        self.assertFalse(part.exists())
        self.assertNotIn("test:Q8_0", self.call("list"))


if __name__ == "__main__":
    unittest.main()
