"""Offline catalog and verified GGUF acquisition for llama-xdna2."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from llama_xdna2_gguf import inspect

REFERENCE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}(?::[A-Za-z0-9][A-Za-z0-9._-]{0,79})?")
SHA256 = re.compile(r"[0-9a-f]{64}")
SHARD = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})\.gguf", re.IGNORECASE)
CHUNK = 1024 * 1024


class ModelError(ValueError):
    pass


def key(reference):
    if not REFERENCE.fullmatch(reference):
        raise ModelError("invalid model reference")
    return reference.casefold()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_catalog(path, trusted):
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != 1 or not isinstance(manifest.get("models"), list):
        raise ModelError(f"unsupported catalog format: {path}")
    if trusted and manifest.get("engine") != "v0.1.1-alpha":
        raise ModelError("catalog compatibility applies to a different engine release")
    entries = {}
    for entry in manifest["models"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise ModelError(f"invalid model entry in {path}")
        name = key(entry["id"])
        if name in entries:
            raise ModelError(f"duplicate catalog reference: {entry['id']}")
        if entry.get("url") is not None:
            if not isinstance(entry["url"], str):
                raise ModelError(f"invalid model URL: {entry['id']}")
            allowed_url(entry["url"])
            sha = entry.get("sha256")
            if (not isinstance(sha, str) or not SHA256.fullmatch(sha)
                    or type(entry.get("bytes")) is not int or entry["bytes"] <= 0):
                raise ModelError(f"download needs both a pinned SHA-256 and size: {entry['id']}")
        for field in ("architecture", "quantization", "source", "revision", "license"):
            if not isinstance(entry.get(field), str):
                raise ModelError(f"missing catalog field {field}: {entry['id']}")
        if not trusted:
            entry = dict(entry, status="experimental", compatibility=unverified(), recommended=False)
            entry.pop("evidence", None)
        entries[name] = entry
    return entries


def unverified():
    return {"cpu": "unverified", "hybrid": "unverified"}


def allowed_url(value, *, tls=False):
    parsed = urllib.parse.urlsplit(value)
    localhost = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if (not parsed.hostname or parsed.username is not None or parsed.password is not None
            or not (parsed.scheme == "https" or (not tls and localhost and parsed.scheme == "http"))):
        raise ModelError("model URLs require HTTPS or a loopback HTTP server")
    return parsed


class Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, new_url):
        allowed_url(new_url, tls=req.type == "https")
        return super().redirect_request(req, fp, code, msg, headers, new_url)


def confirm(prompt, yes):
    if yes:
        return
    try:
        answer = input(prompt + " [y/N] ").strip().lower()
    except EOFError:
        answer = ""
    if answer not in ("y", "yes", "o", "oui"):
        raise ModelError("operation cancelled")


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(data, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            fsync_dir(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


class Store:
    def __init__(self):
        base = os.environ.get("XDG_DATA_HOME")
        base = Path(base) if base and Path(base).is_absolute() else Path.home() / ".local/share"
        self.root = base / "llama-xdna2" / "models"
        self.objects = self.root / "objects"
        self.refs = self.root / "refs"
        self.partial = self.root / "partial"

    @contextmanager
    def locked(self):
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.root / ".lock").open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            for path in (self.objects, self.refs, self.partial):
                path.mkdir(mode=0o700, exist_ok=True)
            yield

    def records(self):
        return [json.loads(path.read_text()) for path in sorted(self.refs.glob("*.json"))]

    def ref(self, name):
        return self.refs / (key(name).replace(":", "@") + ".json")

    def get(self, name):
        path = self.ref(name)
        return json.loads(path.read_text()) if path.is_file() else None

    def object_path(self, identity):
        if not SHA256.fullmatch(identity):
            raise ModelError("invalid stored model digest")
        return self.objects / identity

    def state(self, record, *, verify=False):
        folder = self.object_path(record["object"])
        for index, file in enumerate(record["files"]):
            part = folder / shard_name(index, len(record["files"]))
            if not part.is_file() or part.stat().st_size != file["bytes"]:
                return "missing or changed"
            if verify and digest(part) != file["sha256"]:
                return "integrity check failed"
        return "installed"

    def publish(self, name, files, metadata, stage):
        identity = files[0]["sha256"] if len(files) == 1 else hashlib.sha256(
            b"gguf-shards-v1\0" + b"".join(bytes.fromhex(file["sha256"]) for file in files)
        ).hexdigest()
        existing = self.get(name)
        if existing and existing["object"] != identity:
            raise ModelError(f"{name} already refers to a different model; use another name")
        folder = self.object_path(identity)
        if folder.is_dir():
            for i, file in enumerate(files):
                current = folder / shard_name(i, len(files))
                if not current.is_file() or digest(current) != file["sha256"]:
                    raise ModelError(f"stored object failed integrity check: {current}")
        else:
            fsync_dir(stage)
            stage.rename(folder)
            fsync_dir(self.objects)
        record = {"id": name, "object": identity, "files": files, "gguf": metadata}
        atomic_json(self.ref(name), record)
        print(f"Installed {name} ({metadata['bytes']} bytes)")

    def remove(self, name, yes):
        with self.locked():
            record = self.get(name)
            if not record:
                raise ModelError(f"model is not installed: {name}")
            confirm(f"Remove {record['id']} from the model store?", yes)
            folder = self.object_path(record["object"])
            self.ref(name).unlink()
            fsync_dir(self.refs)
            if not any(other["object"] == record["object"] for other in self.records()) and folder.exists():
                shutil.rmtree(folder)
                fsync_dir(self.objects)
            print(f"Removed {record['id']}")


def shard_name(index, count):
    return "model.gguf" if count == 1 else f"model-{index + 1:05d}-of-{count:05d}.gguf"


def split_paths(path, metadata):
    count = metadata["shards"]
    if count == 1 and metadata["shard"] == 0:
        return [path]
    match = SHARD.fullmatch(path.name)
    if not (match and 1 < count <= 99999 and int(match[3]) == count
            and int(match[2]) == metadata["shard"] + 1):
        raise ModelError("split GGUF requires the original NAME-NNNNN-of-NNNNN.gguf filenames")
    return [path.with_name(f"{match[1]}-{index:05d}-of-{count:05d}.gguf") for index in range(1, count + 1)]


def regular_size(path):
    file = path.stat()
    if not stat.S_ISREG(file.st_mode):
        raise ModelError(f"expected a regular file: {path}")
    return file.st_size


def space(path, needed):
    free = shutil.disk_usage(path).free
    if free < needed:
        raise ModelError(f"insufficient disk space: need {needed} bytes, have {free} in {path}")


def matching(entries, size, sha):
    return next((entry for entry in entries.values()
                 if entry.get("sha256") == sha and entry.get("bytes") == size), None)


def import_model(store, path, name, entries):
    regular_size(path)
    sources = split_paths(path, inspect(path))
    with store.locked(), tempfile.TemporaryDirectory(dir=store.objects, prefix=".import-") as directory:
        stage = Path(directory) / "object"
        stage.mkdir()
        space(stage, sum(regular_size(source) for source in sources))
        files, parts = [], []
        for i, source in enumerate(sources):
            target = stage / shard_name(i, len(sources))
            with source.open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing, CHUNK)
                outgoing.flush()
                os.fsync(outgoing.fileno())
            actual = inspect(target)
            if actual["shard"] != i or actual["shards"] != len(sources):
                raise ModelError(f"invalid split metadata in {source.name}")
            parts.append(actual)
            files.append({"bytes": actual["bytes"], "sha256": digest(target), "original_name": source.name})
        first = parts[0]
        if any(part["architecture"] not in (None, first["architecture"]) or part["byte_order"] != first["byte_order"]
               or part["split_tensors"] != first["split_tensors"] for part in parts):
            raise ModelError("inconsistent GGUF shards")
        if len(parts) > 1 and (not any(part["tensors"] for part in parts)
                              or sum(part["tensors"] for part in parts) != first["split_tensors"]):
            raise ModelError("GGUF shard tensor count mismatch")
        metadata = dict(first, bytes=sum(p["bytes"] for p in parts), parameters=sum(p["parameters"] for p in parts),
                        tensors=sum(p["tensors"] for p in parts))
        metadata["tensor_types"] = {}
        for part in parts:
            for kind, count in part["tensor_types"].items():
                metadata["tensor_types"][kind] = metadata["tensor_types"].get(kind, 0) + count
        entry = matching(entries, files[0]["bytes"], files[0]["sha256"]) if len(files) == 1 else None
        auto = re.sub(r"[^a-zA-Z0-9._-]+", "-", path.stem).strip(".-_")[:80] or "gguf"
        name = name or (entry["id"] if entry else f"local:{auto}")
        store.publish(name, files, metadata, stage)


def progress(done, total, start=False):
    label = "Resuming" if start and done else "Downloading"
    print(f"{label} {done}/{total} bytes ({100 * done // total}%)", file=sys.stderr, flush=True)


def download(entry, part):
    total = entry["bytes"]
    if part.exists() and regular_size(part) > total:
        part.unlink()
    offset = regular_size(part) if part.exists() else 0
    if offset < total:
        space(part.parent, total - offset)
        headers = {"Accept-Encoding": "identity", "User-Agent": "llama-xdna2/v0.1.1-alpha"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(entry["url"], headers=headers)
        try:
            with urllib.request.build_opener(Redirects()).open(request, timeout=30) as response:
                if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                    raise ModelError("download returned an unexpected content encoding")
                if response.status == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{total - 1}/{total}":
                        raise ModelError("invalid Content-Range; partial file preserved")
                elif response.status == 200:
                    if response.headers.get("Content-Range"):
                        raise ModelError("unexpected Content-Range in full response")
                    # Truncation releases the bytes already occupied by the partial.
                    space(part.parent, total - offset)
                    offset = 0
                else:
                    raise ModelError(f"unexpected download HTTP status {response.status}")
                length = response.headers.get("Content-Length")
                if length is not None and (not length.isdecimal() or int(length) != total - offset):
                    raise ModelError("server content length differs from catalog")
                progress(offset, total, start=True)
                done, last = offset, time.monotonic()
                with part.open("ab" if offset else "wb") as stream:
                    try:
                        while block := response.read1(CHUNK):
                            if len(block) > total - done:
                                raise ModelError("download exceeded catalog size")
                            stream.write(block)
                            done += len(block)
                            if done == total or time.monotonic() - last >= 3:
                                progress(done, total)
                                last = time.monotonic()
                    finally:
                        stream.flush()
                        os.fsync(stream.fileno())
                if done != total:
                    raise ModelError(f"download interrupted at {done}/{total} bytes; repeat pull to resume")
        except (OSError, http.client.HTTPException) as error:
            raise ModelError(f"download failed: {error}; repeat pull to resume") from error
    if digest(part) != entry["sha256"]:
        part.unlink()
        raise ModelError("download SHA-256 mismatch; invalid partial file removed")


def pull(store, entry, yes):
    name = entry["id"]
    if not entry.get("url"):
        raise ModelError(f"no verified download for {name}; use model import with a local GGUF")
    with store.locked():
        record = store.get(name)
        if record:
            if record["object"] != entry["sha256"]:
                raise ModelError(f"{name} is already installed with a different digest")
            path = store.object_path(record["object"]) / "model.gguf"
            if store.state(record) != "installed" or digest(path) != entry["sha256"]:
                raise ModelError(f"{name} failed integrity checks; remove the registration and reimport or pull")
            print(f"Already installed {name}")
            return
        part = store.partial / (entry["sha256"] + ".part")
        cached = store.object_path(entry["sha256"]) / "model.gguf"
        use_cache = cached.is_file()
        if not use_cache:
            print(f"{name}: {entry['bytes']} bytes, {entry['license']}, {entry['url']}")
            if entry.get("license_url"):
                print(f"License: {entry['license_url']}")
            confirm("Download this model?", yes)
            download(entry, part)
        source = cached if use_cache else part
        metadata = inspect(source)
        if (metadata["shards"] != 1 or metadata["architecture"] != entry["architecture"]
                or metadata["quantization"] != entry["quantization"]):
            raise ModelError("downloaded GGUF metadata differs from catalog")
        with tempfile.TemporaryDirectory(dir=store.objects, prefix=".pull-") as directory:
            stage = Path(directory) / "object"
            stage.mkdir()
            os.link(source, stage / "model.gguf")
            found = {"bytes": entry["bytes"], "sha256": entry["sha256"], "original_name": entry.get("filename")}
            store.publish(name, [found], metadata, stage)
        part.unlink(missing_ok=True)


def resolve(entries, reference, quant=None):
    if not quant and key(reference) in entries:
        return entries[key(reference)]
    candidates = [m for name, m in entries.items() if name.split(":", 1)[0] == key(reference)
                  and (not quant or m["quantization"].casefold() == quant.casefold())]
    if len(candidates) == 1:
        return candidates[0]
    recommended = [m for m in candidates if m.get("recommended")]
    if not quant and len(recommended) == 1:
        return recommended[0]
    if candidates:
        raise ModelError("ambiguous model reference; choose one of " + ", ".join(e["id"] for e in candidates))
    raise ModelError(f"unknown model: {reference}")


def show_info(store, reference, entries):
    record = store.get(reference)
    if not record:
        print(json.dumps(resolve(entries, reference), indent=2))
        return
    first = record["files"][0]
    entry = matching(entries, first["bytes"], first["sha256"]) if len(record["files"]) == 1 else None
    data = dict(entry) if entry else {"status": "experimental", "compatibility": unverified()}
    data.update(record["gguf"])
    if entry:
        for field in ("license", "license_url", "source"):
            if entry.get(field):
                data[field] = entry[field]
        data["catalog_id"] = entry["id"]
    data.update(id=record["id"], state=store.state(record, verify=True), files=record["files"],
                sha256=first["sha256"] if len(record["files"]) == 1 else None,
                path=str(store.object_path(record["object"]) / shard_name(0, len(record["files"]))))
    if data["state"] != "installed":
        data.update(status="experimental", compatibility=unverified())
    print(json.dumps(data, indent=2))


def add_commands(parent):
    model = parent.add_parser("model", help="manage GGUF models")
    model.add_argument("--catalog", type=Path, help="supplemental local catalog JSON")
    commands = model.add_subparsers(dest="action", required=True)
    search = commands.add_parser("search", help="search the local catalog")
    search.add_argument("query", nargs="?", default="")
    commands.add_parser("list", help="list installed models")
    info = commands.add_parser("info", help="show model metadata and compatibility")
    info.add_argument("reference")
    fetch = commands.add_parser("pull", help="download and verify a catalog model")
    fetch.add_argument("reference")
    fetch.add_argument("--quantization")
    local = commands.add_parser("import", help="copy a local GGUF into the model store")
    local.add_argument("path", type=Path)
    local.add_argument("--name", type=key)
    remove = commands.add_parser("remove", help="remove a model after confirmation")
    remove.add_argument("reference")
    for command in (fetch, remove):
        command.add_argument("--yes", action="store_true", help="explicitly confirm without prompting")


def run(args, builtin):
    entries = read_catalog(builtin, trusted=True)
    if args.catalog:
        extra = read_catalog(args.catalog, trusted=False)
        if entries.keys() & extra.keys():
            raise ModelError("supplemental catalog cannot override built-in entries")
        entries.update(extra)
    store = Store()
    if args.action == "search":
        print("MODEL\tQUANTIZATION\tBYTES\tSTATUS\tCPU\tHYBRID XDNA2")
        for entry in entries.values():
            if args.query.casefold() in " ".join(entry[k] for k in ("id", "quantization", "architecture")).casefold():
                compat = entry["compatibility"]
                status = entry["status"] + (" (recommended)" if entry.get("recommended") else "")
                print(entry["id"], entry["quantization"], entry.get("bytes") or "-", status,
                      compat["cpu"], compat["hybrid"], sep="\t")
    elif args.action == "list":
        print("MODEL\tQUANTIZATION\tBYTES\tSTATE")
        for record in store.records():
            print(record["id"], record["gguf"]["quantization"] or "-", record["gguf"]["bytes"],
                  store.state(record), sep="\t")
    elif args.action == "info":
        show_info(store, args.reference, entries)
    elif args.action == "import":
        import_model(store, args.path, args.name, entries)
    elif args.action == "pull":
        pull(store, resolve(entries, args.reference, args.quantization), args.yes)
    elif args.action == "remove":
        store.remove(args.reference, args.yes)
    return 0
