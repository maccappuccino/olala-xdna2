Olala XDNA2 v0.1.1-alpha — Safe2 pour Krackan

FR — Conserver ensemble bin/, lib/, share/ et les liens symboliques relatifs.
Fournir le fichier Olala-v1.0-mini-7A1B-q8_0-safe2.gguf séparément.
Le mode NPU exige le pilote amdxdna, son firmware et l’accès à /dev/accel.
Le serveur écoute sur 127.0.0.1 par défaut, en HTTP.

EN — Keep bin/, lib/, share/ and the relative symlinks together.
Supply Olala-v1.0-mini-7A1B-q8_0-safe2.gguf separately.
NPU mode requires the amdxdna driver, its firmware and access to /dev/accel.
The server listens on 127.0.0.1 over HTTP by default.

    ./bin/olala chat --backend cpu --model /path/to/safe2.gguf
    ./bin/olala serve --backend npu --model /path/to/safe2.gguf -- --port 8080
    sha256sum -c SHA256SUMS

Ubuntu 26.04 x86_64 · Krackan Ryzen AI 5 340 · Linux 7.0.0-48-generic
Bash, realpath, glibc 2.43, libstdc++.so.6, libgcc_s.so.1, libgomp.so.1
Licences / Licenses: share/olala/licenses/
Provenance AIE / AIE provenance: share/olala/aie-provenance.json
