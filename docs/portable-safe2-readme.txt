llama-xdna2 v0.1.2-alpha — moteur portable pour Krackan

FR — Conserver ensemble bin/, lib/, share/ et les liens symboliques relatifs.
Fournir les modèles GGUF séparément. Olala Safe2, BF16 HIGHEST et BF16 MEDIUM
sont complétés par les profils Q/O pour Qwen3 1.7B et Ministral 3 8B Instruct Q8_0.
Le mode NPU exige le pilote amdxdna, son firmware et l’accès à /dev/accel.
Le serveur écoute sur 127.0.0.1 par défaut, en HTTP.
Le profil BF16 résident 8/24 exige NumPy et ml_dtypes. Choisir au besoin
l’interpréteur Python avec LLAMA_XDNA2_RESIDENT_PYTHON (chemin absolu).

EN — Keep bin/, lib/, share/ and the relative symlinks together.
Supply the GGUF models separately. The Q/O profiles for Qwen3 1.7B and
Ministral 3 8B Instruct Q8_0 complement Olala Safe2, BF16 HIGHEST and BF16 MEDIUM.
NPU mode requires the amdxdna driver, its firmware and access to /dev/accel.
The server listens on 127.0.0.1 over HTTP by default.
The BF16 resident 8/24 profile needs NumPy and ml_dtypes. Set
LLAMA_XDNA2_RESIDENT_PYTHON to an absolute Python path when using a venv.

    ./bin/olala chat --backend cpu --model /path/to/safe2.gguf
    ./bin/olala serve --backend npu --model /path/to/safe2.gguf -- --port 8080
    ./bin/olala chat --backend npu --npu-profile bf16-highest --model /path/to/bf16.gguf
    ./bin/olala chat --backend npu --npu-profile bf16-medium --model /path/to/bf16.gguf
    ./bin/olala chat --backend npu --npu-profile bf16-resident --model /path/to/bf16.gguf
    ./bin/olala chat --backend npu --npu-profile qwen3-qo --model /path/to/qwen3.gguf
    ./bin/olala chat --backend npu --npu-profile ministral8b-qo --model /path/to/ministral-8b.gguf
    sha256sum -c SHA256SUMS

Ubuntu 26.04 x86_64 · Krackan Ryzen AI 5 340 · Linux 7.0.0-48-generic
Bash, realpath, glibc 2.43, libstdc++.so.6, libgcc_s.so.1, libgomp.so.1
Licences / Licenses: share/olala/licenses/
Provenance AIE / AIE provenance: share/olala/aie-provenance.json
Provenance Q/O / Q/O provenance: share/olala/attention-aie-provenance.json
Provenance MEDIUM / MEDIUM provenance: share/olala/medium-aie-provenance.json
Provenance du résident / Resident provenance: share/olala/resident-aie-provenance.json
