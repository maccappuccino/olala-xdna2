"""Extract the pinned Radeon ROCm SDK for gfx1152 into .work."""

import fcntl
import hashlib
from pathlib import Path
from shutil import copyfileobj
import subprocess
from urllib.request import urlopen


VERSION = "7.14.0~pre3-29052710811"
BASE_URL = "https://repo.radeon.com/rocmradeon/apt/26.13/pool/main/a"
PACKAGES = {
    "amdrocm-base7.14": "66e5e1a6d17d06b1ede88b6067d2e4e0c1abbae8795380dd823e22ec0fbf4745",
    "amdrocm-blas-dev7.14": "463334c286c546ad28be38a3124350c115bb0315fb8826254da42b9a3dd09da9",
    "amdrocm-blas-host7.14": "43a6bf7f035ae5db4a77a1aa2ead2672f951a1ae8c0b3806423bfae265d6cb04",
    "amdrocm-blas7.14-gfx1152": "4521e0269853fc0e17ee2b3e0d9b70d0715319c33ee74fa792ad356cdf434e5f",
    "amdrocm-hipblas-common-dev7.14": "a06f143be267bfe8ec71c3571b173d568414cedf7cdd5ae19ca09cdbe951be2f",
    "amdrocm-llvm-dev7.14": "831a6bb61ca04aa22bceb2f9c2e8a0e82a6737a75d843524f66f25b926f692fa",
    "amdrocm-llvm7.14": "5c623fca2226b82a8f75868b641e8c4f01c65e57c0b9de6f7e7209eba9b9b45a",
    "amdrocm-math-common7.14": "429323a9f7f95c90d78b6a04c3a0d4b46b5009cfe2456f79ac431aa77f355a2d",
    "amdrocm-profiler-base7.14": "596630e3e359a46286bf9641ff44c93565a75db4cf2ec5df3f48c4720f15cd58",
    "amdrocm-runtime-dev7.14": "f3305977571abce8015e6ef837ccf790589fe3bb1758b976417ed9a1e435db15",
    "amdrocm-runtime7.14": "b8f3b3b874b97ad60b9f9d8b8f6519dbeff164ebc94a871f21c5b6f2e1f8203f",
    "amdrocm-solver-host7.14": "52789cf6c89271cdc122187765e720fe7a1f3b402b76d42f156eacd9c59d9f30",
    "amdrocm-solver7.14-gfx1152": "e3ce4043f2a17d9cc2ed0c56c444afbbdba5130a0a4a505d085548f06ade20fa",
    "amdrocm-sparse-host7.14": "c909ae5bc94d608ea36d71fbb3b318848cf5261600690c9369e6cb777e2feeaa",
    "amdrocm-sparse7.14-gfx1152": "8e2193380a219451825edb43a5ac988665050b46977fe545b834db3a157799f8",
    "amdrocm-sysdeps7.14": "64cf9d7cba3d84196b1ef4c5bb4360b4a18f71ebb8ca5156b5f4c51f53da2a1b",
}


def digest(path):
    with path.open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def main():
    directory = Path(__file__).resolve().parents[1] / ".work/radeon/amd-rocm"
    archives = directory / "debs"
    archives.mkdir(parents=True, exist_ok=True)
    with (directory / "extract.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, sha256 in PACKAGES.items():
            archive = archives / f"{name}_{VERSION}_amd64.deb"
            if not archive.is_file() or digest(archive) != sha256:
                partial = archive.with_suffix(".partial")
                with urlopen(f"{BASE_URL}/{name}/{archive.name}", timeout=90) as response:
                    with partial.open("wb") as target:
                        copyfileobj(response, target)
                if digest(partial) != sha256:
                    raise RuntimeError(f"SHA256 mismatch for {archive.name}")
                partial.replace(archive)
            subprocess.run(["dpkg-deb", "-x", archive, directory / "root"], check=True)
    print(directory / "root/opt/rocm/core-7.14")


if __name__ == "__main__":
    main()
