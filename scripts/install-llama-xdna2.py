#!/usr/bin/env python3
"""Offline installer and diagnostics for the validated llama-xdna2 engine."""

import argparse
import fcntl
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import uuid

NAME = "llama-xdna2"
VERSION = "v0.1.2-alpha"
BUNDLE = "olala-xdna2-0.1.2-alpha-linux-x86_64-krackan"
GENERIC_BUNDLE = "olala-xdna2-0.1.2-alpha-linux-x86_64-generic"
GENERIC_MARKER = Path("share/llama-xdna2/linux-x86_64-generic")
BUNDLES = (BUNDLE, GENERIC_BUNDLE)
KERNEL = "7.0.0-48-generic"
FIRMWARE = "1.1.2.64"
LOADER = Path("/lib64/ld-linux-x86-64.so.2")
CPU_FLAGS = set("""
    avx avx2 fma f16c bmi1 bmi2 abm popcnt sse4_1 sse4_2 sse4a
    avx512f avx512bw avx512cd avx512dq avx512vl avx512ifma avx512vbmi
    avx512_vbmi2 avx512_vnni avx512_bf16 avx512_bitalg avx512_vpopcntdq
    avx512_vp2intersect avx_vnni gfni vaes vpclmulqdq
""".split())
RELEASE_NAME = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[a-zA-Z0-9.-]+)?-[0-9a-f]{32}")
DIGEST = re.compile(r"[a-fA-F0-9]{64}")


class InstallError(Exception):
    pass


def read_value(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def generic_bundle(release):
    return (release / GENERIC_MARKER).is_file()


def glibc_issue(required):
    try:
        version = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (OSError, ValueError):
        version = ""
    match = re.fullmatch(r"glibc (\d+)\.(\d+)(?:\.\d+)?", version)
    if not match or tuple(map(int, match.groups())) < required:
        minimum = ".".join(map(str, required))
        return f"glibc {minimum} or newer required (found {version or 'unknown'})"
    return None


def generic_cpu_issues(release):
    issues = []
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        issues.append("Linux x86_64 required")
    if problem := glibc_issue((2, 39)):
        issues.append(problem)
    if not LOADER.is_file():
        issues.append(f"missing ELF loader {LOADER}")
    if not issues:
        for relative in ("bin/llama-cli", "bin/llama-server", "bin/libggml-cpu-x64.so"):
            if problem := loader_issue(release / relative):
                issues.append(problem)
    return issues


def cpu_issues(release):
    if generic_bundle(release):
        return generic_cpu_issues(release)
    issues = []
    found_cpu = False
    for block in read_value(Path("/proc/cpuinfo")).split("\n\n"):
        fields = dict((key.strip(), value.strip()) for key, _, value in
                      (line.partition(":") for line in block.splitlines()))
        if "flags" not in fields:
            continue
        found_cpu = True
        missing = CPU_FLAGS - set(fields["flags"].split())
        if missing:
            issues.append("missing CPU features: " + ", ".join(sorted(missing)))
        if (fields.get("vendor_id"), fields.get("cpu family"), fields.get("model")) != ("AuthenticAMD", "26", "96"):
            issues.append("CPU outside the qualified AMD Krackan family/model (26/96)")
        if issues:
            break
    if platform.system() != "Linux" or platform.machine() != "x86_64" or not found_cpu:
        issues.append("Linux x86_64 CPU information unavailable")
    if problem := glibc_issue((2, 43)):
        issues.append(problem)
    if not LOADER.is_file():
        issues.append(f"missing ELF loader {LOADER}")
    for command in ("bash", "realpath"):
        if shutil.which(command) is None:
            issues.append(f"missing host command: {command}")
    if not issues:
        for relative in ("bin/llama-cli", "bin/llama-server"):
            problem = loader_issue(release / relative)
            if problem:
                issues.append(problem)
    return issues


def loader_issue(path):
    if not path.is_file():
        return f"missing binary: {path.name}"
    env = {key: value for key, value in os.environ.items() if not key.startswith("LD_")}
    result = subprocess.run([LOADER, "--list", path], env=env, capture_output=True, text=True)
    if result.returncode:
        return f"{path.name}: " + (result.stderr.strip() or result.stdout.strip() or
                                   f"ELF loader exited {result.returncode}")
    return None


def npu_issues(release):
    if generic_bundle(release):
        return ["this Linux x86_64 generic distribution provides only the CPU backend"]
    issues = []
    if platform.release() != KERNEL:
        issues.append(f"kernel {platform.release()} outside the qualified version {KERNEL}")
    plugin = release / "lib/libolala-native-mamba.so"
    if LOADER.is_file():
        problem = loader_issue(plugin)
        if problem:
            issues.append(problem)
    else:
        issues.append(f"missing ELF loader {LOADER}")
    devices = []
    for accel in sorted(Path("/sys/class/accel").glob("accel[0-9]*")):
        device = accel / "device"
        if (read_value(device / "vendor"), read_value(device / "device")) == ("0x1022", "0x17f0"):
            devices.append((accel.name, device))
    if not devices:
        if not Path("/sys/module/amdxdna").is_dir():
            issues.append("amdxdna driver not loaded or not visible in sysfs")
        return issues + ["AMD Krackan NPU (PCI 1022:17f0) not enumerated by the accel driver"]
    failures = []
    for name, device in devices:
        device_issues = []
        if not (device / "driver").is_symlink() or (device / "driver").resolve().name != "amdxdna":
            device_issues.append(f"{name}: amdxdna is not bound to the device")
        version = read_value(device / "fw_version")
        if version != FIRMWARE:
            device_issues.append(f"{name}: running firmware {version or 'unreadable'}, qualified version {FIRMWARE}")
        node = Path("/dev/accel") / name
        try:
            if not stat.S_ISCHR(node.stat().st_mode):
                raise InstallError("not a character device")
            os.close(os.open(node, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW))
        except (OSError, InstallError) as error:
            device_issues.append(f"{node}: read/write open failed ({error})")
        if not device_issues:
            return issues
        failures.extend(device_issues)
    return issues + failures


def report(label, issues, ready):
    print(f"{label}: {'unavailable' if issues else ready}", flush=True)
    for issue in issues:
        print(f"  - {issue}", flush=True)


def report_platform():
    try:
        distro = platform.freedesktop_os_release()
    except OSError:
        distro = {}
    if (distro.get("ID"), distro.get("VERSION_ID")) != ("ubuntu", "26.04"):
        print("Host distribution outside qualification (Ubuntu 26.04 x86_64).", flush=True)


def doctor_generic(release):
    issues = generic_cpu_issues(release)
    backend = None
    if not issues:
        env = {key: value for key, value in os.environ.items()
               if not key.startswith(("LD_", "LLAMA_ARG_", "OLALA_")) and key != "GGML_BACKEND_PATH"}
        try:
            result = subprocess.run([release / "bin/llama-cli", "--log-verbosity", "4", "--list-devices"], env=env,
                                    capture_output=True, text=True, timeout=15)
            matches = re.findall(r"loaded CPU backend from .*?/(libggml-cpu-[a-zA-Z0-9_-]+\.so)",
                                 result.stderr + result.stdout)
            if result.returncode or not matches:
                issues.append("GGML could not load a CPU backend: " +
                              (result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"))
            else:
                backend = matches[-1]
        except (OSError, subprocess.TimeoutExpired) as error:
            issues.append(f"GGML CPU backend probe failed: {error}")
    print("Distribution: linux-x86_64-generic")
    report("CPU", issues, f"available (GGML selected {backend})")
    report("NPU", npu_issues(release), "available")
    return 1 if issues else 0


def doctor(release):
    if generic_bundle(release):
        return doctor_generic(release)
    report_platform()
    cpu = cpu_issues(release)
    npu = npu_issues(release)
    report("CPU", cpu, "available (Krackan ISA, glibc and runtime libraries)")
    report("NPU", npu, f"available (amdxdna, firmware {FIRMWARE}, read/write access)")
    print("Probe only. Backend selection and execution are separate.")
    return 1 if cpu else 2 if npu else 0


def parse_sums(lines):
    checksums = {}
    for line in lines.splitlines():
        match = re.fullmatch(r"([a-fA-F0-9]{64}) [ *](.+)", line)
        if not match or match[2] in checksums:
            raise InstallError("invalid or duplicate SHA-256 manifest entry")
        checksums[match[2]] = match[1].lower()
    return checksums


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_digest(args):
    signed = (args.checksums, args.signature, args.public_key)
    if args.sha256 and DIGEST.fullmatch(args.sha256) and not any(signed):
        return args.sha256.lower()
    if args.sha256 or not all(signed):
        raise InstallError("supply a trusted --sha256, or all of --checksums, --signature and --public-key")
    if shutil.which("openssl") is None:
        raise InstallError("missing openssl CLI, required for signature verification")
    manifest = args.checksums.read_bytes()
    result = subprocess.run(["openssl", "dgst", "-sha256", "-verify", str(args.public_key),
                             "-signature", str(args.signature)], input=manifest, capture_output=True)
    if result.returncode:
        raise InstallError("checksum signature verification failed: " +
                           (result.stderr or result.stdout).decode(errors="replace").strip())
    digest = parse_sums(manifest.decode()).get(args.archive.name)
    if digest is None:
        raise InstallError(f"signed manifest has no entry for {args.archive.name}")
    return digest


def require_space(directory, needed):
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise InstallError(f"insufficient disk space in {directory}: need {needed} bytes, have {free}")


def unpack(snapshot, destination):
    with tarfile.open(snapshot, "r:gz") as archive:
        members = {}
        for member in archive:
            path = PurePosixPath(member.name)
            if not path.parts or path.parts[0] not in BUNDLES or ".." in path.parts or path in members:
                raise InstallError(f"unsafe or duplicate archive path: {member.name}")
            if not (member.isdir() or member.isfile() or member.issym()):
                raise InstallError(f"unsupported archive entry: {member.name}")
            members[path] = member
        roots = {path.parts[0] for path in members}
        if len(roots) != 1:
            raise InstallError("the archive must contain exactly one distribution")
        root = PurePosixPath(roots.pop())
        if root not in members or not members[root].isdir():
            raise InstallError("missing archive root directory")
        for path, member in members.items():
            if path != root and (path.parent not in members or not members[path.parent].isdir()):
                raise InstallError(f"missing real parent directory for {path}")
            if member.issym():
                target = path.parent / member.linkname
                if (path.parent != root / "lib" or not path.name.endswith(".so.0")
                        or "/" in member.linkname or member.linkname in ("", ".", "..")
                        or target not in members or not members[target].isfile()
                        or not member.linkname.startswith(path.name + ".")):
                    raise InstallError(f"unexpected archive symlink: {path}")
        require_space(destination, sum(((m.size + 4095) // 4096) * 4096 + 4096
                                       for m in members.values()) + 1024 * 1024)
        for path, member in sorted(members.items(), key=lambda entry: len(entry[0].parts)):
            output = destination.joinpath(*path.relative_to(root).parts)
            if member.isdir():
                output.mkdir(exist_ok=True)
            elif member.issym():
                output.symlink_to(member.linkname)
            else:
                with archive.extractfile(member) as source, output.open("xb") as target:
                    shutil.copyfileobj(source, target)
                output.chmod(0o755 if member.mode & 0o111 else 0o644)

    if generic_bundle(destination) != (root.name == GENERIC_BUNDLE):
        raise InstallError("archive root and distribution marker disagree")
    manifest = destination / "SHA256SUMS"
    expected = parse_sums(manifest.read_text())
    actual = {file.relative_to(destination).as_posix(): file for file in destination.rglob("*")
              if not file.is_symlink() and file.is_file() and file != manifest}
    if expected.keys() != actual.keys():
        raise InstallError("archive manifest does not cover exactly the installed files")
    for name, file in actual.items():
        if sha(file) != expected[name]:
            raise InstallError(f"file checksum mismatch: {name}")


def owned_directory(path, create):
    if create:
        path.mkdir(exist_ok=True)
    details = path.lstat()
    if not stat.S_ISDIR(details.st_mode) or details.st_uid != os.geteuid():
        raise InstallError(f"expected a real user-owned directory: {path}")


def managed_release(path):
    return (bool(RELEASE_NAME.fullmatch(path.name)) and not path.is_symlink()
            and path.is_dir() and read_value(path / ".llama-xdna2-install") == path.name)


def checked_link(path, target):
    if os.path.lexists(path) and (not path.is_symlink() or os.readlink(path) != target):
        raise InstallError(f"path belongs to another installation: {path}")


def change_installation(args):
    if os.geteuid() == 0:
        raise InstallError("run as a regular user")
    installing = args.command == "install"
    digest = expected_digest(args) if installing else None
    prefix = args.prefix.expanduser().resolve()
    if not prefix.exists():
        if not installing:
            print(f"No installation in {prefix}")
            return
        ancestor = next(parent for parent in prefix.parents if parent.exists())
        owned_directory(ancestor, False)
        prefix.mkdir(parents=True)
    owned_directory(prefix, False)
    fd = os.open(prefix, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        bin_dir = prefix / "bin"
        lib_dir = prefix / "lib"
        store = lib_dir / NAME
        current = store / "current"
        launcher = bin_dir / NAME
        expected_link = f"../lib/{NAME}/current/bin/{NAME}"
        for directory in (bin_dir, lib_dir, store):
            if not installing and not os.path.lexists(directory):
                print(f"No installation in {prefix}")
                return
            owned_directory(directory, installing)
        checked_link(launcher, expected_link)
        active = None
        if os.path.lexists(current):
            if not current.is_symlink():
                raise InstallError(f"path belongs to another installation: {current}")
            active_name = os.readlink(current)
            active = store / active_name
            if not RELEASE_NAME.fullmatch(active_name) or not managed_release(active):
                raise InstallError(f"invalid managed release: {current}")
        if installing:
            activate(args, digest, store, current, active, launcher, expected_link)
        else:
            launcher.unlink(missing_ok=True)
            current.unlink(missing_ok=True)
            for entry in store.iterdir():
                if managed_release(entry):
                    shutil.rmtree(entry)
            if not any(store.iterdir()):
                store.rmdir()
            print(f"Uninstalled {NAME} from {prefix}. User data and models preserved.")
    finally:
        os.close(fd)


def activate(args, digest, store, current, active, launcher, expected_link):
    if not args.archive.is_file():
        raise InstallError(f"archive must be a regular file: {args.archive}")
    require_space(store, args.archive.stat().st_size + 1024 * 1024)
    name = f"{VERSION}-{uuid.uuid4().hex}"
    release = store / name
    with tempfile.TemporaryDirectory(prefix=".staging-", dir=store) as temporary:
        stage = Path(temporary)
        snapshot = stage / "package.tar.gz"
        shutil.copyfile(args.archive, snapshot)
        if sha(snapshot) != digest:
            raise InstallError(f"archive SHA-256 mismatch: {args.archive}")
        package = stage / "package"
        package.mkdir()
        unpack(snapshot, package)
        if generic_bundle(package):
            print("Distribution: linux-x86_64-generic")
        else:
            report_platform()
        cpu = cpu_issues(package)
        report("CPU", cpu, "available")
        if cpu:
            raise InstallError("CPU prerequisites not met")
        report("NPU", npu_issues(package), "available")
        command = package / "bin" / NAME
        with command.open("xb") as output:
            output.write(Path(__file__).read_bytes())
        command.chmod(0o755)
        (package / ".llama-xdna2-install").write_text(name + "\n")
        pending = stage / "next"
        pending.symlink_to(name)
        package.rename(release)
        try:
            if not launcher.is_symlink():
                launcher.symlink_to(expected_link)
            os.replace(pending, current)
        except OSError:
            if active is None and launcher.is_symlink() and os.readlink(launcher) == expected_link:
                launcher.unlink()
            shutil.rmtree(release)
            raise
    for entry in store.iterdir():
        if entry not in (release, active) and managed_release(entry):
            try:
                shutil.rmtree(entry)
            except OSError as error:
                print(f"Could not remove older release {entry}: {error}", file=sys.stderr)
    print(f"Installed {NAME} {VERSION}. Command: {launcher}")
    if shutil.which(NAME) != str(launcher):
        print(f"For this shell: export PATH={shlex.quote(str(launcher.parent))}:\"$PATH\"")


def main():
    if Path(sys.argv[0]).name == NAME:
        release = Path(__file__).resolve().parent.parent
        parser = argparse.ArgumentParser(prog=NAME, description="Local GGUF inference engine")
        parser.add_argument("--version", action="version", version=f"{NAME} {VERSION}")
        commands = parser.add_subparsers(dest="command", required=True)
        commands.add_parser("doctor", help="check CPU and NPU availability")
        package = release / "share" / NAME
        ui = None
        if (package / "llama_xdna2_models.py").is_file():
            sys.dont_write_bytecode = True
            sys.path.insert(0, str(package))
            import llama_xdna2_models as models
            models.add_commands(commands)
            if (package / "llama_xdna2_ui.py").is_file():
                import llama_xdna2_ui as ui
                ui.add_commands(commands)
        args = parser.parse_args()
        if args.command == "doctor":
            return doctor(release)
        try:
            catalog = package / "catalog.json"
            if args.command == "model":
                return models.run(args, catalog)
            return ui.run(args, release, catalog, cpu_issues, npu_issues, generic=generic_bundle(release))
        except KeyboardInterrupt:
            print(f"{NAME}: interrupted", file=sys.stderr)
            return 130
    parser = argparse.ArgumentParser(description="Install or uninstall the validated llama-xdna2 bundle")
    commands = parser.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="install, reinstall or update")
    uninstall = commands.add_parser("uninstall", help="remove managed software and keep user data")
    for command in (install, uninstall):
        command.add_argument("--prefix", type=Path, default=Path.home() / ".local",
                             help="installation prefix (default: ~/.local)")
    install.add_argument("--archive", required=True, type=Path, help="local portable .tar.gz")
    install.add_argument("--sha256", help="trusted SHA-256 of the archive")
    install.add_argument("--checksums", type=Path, help="signed SHA256SUMS listing the archive")
    install.add_argument("--signature", type=Path, help="detached OpenSSL SHA-256 signature")
    install.add_argument("--public-key", type=Path, help="trusted signing public key in PEM format")
    change_installation(parser.parse_args())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (InstallError, OSError, tarfile.TarError, ValueError) as error:
        sys.exit(f"{NAME}: {error}")
