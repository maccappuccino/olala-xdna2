#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
job=$(realpath -- "${1:?supply the build directory under .work}")
[[ $job == "$root/.work/"* ]] || exit 2
name=olala-xdna2-0.1.2-alpha-linux-x86_64-generic
archive=llama-xdna2-v0.1.2-alpha-ui-linux-x86_64-generic.tar.gz
stage=$(mktemp -d "$job/.stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
base="$stage/$name"
bin="$job/build/bin"
share="$base/share/llama-xdna2"
licenses="$base/share/olala/licenses"
mkdir -p "$base"/{bin,lib} "$share" "$licenses"
cp "$bin"/{llama-cli,llama-server,libggml-cpu-*.so} "$base/bin/"
test -f "$base/bin/libggml-cpu-x64.so"
for library in libggml libggml-base libllama libllama-common libmtmd; do
    cp -a "$bin/$library.so."* "$base/lib/"
done
cp "$bin"/{libllama-cli-impl.so,libllama-server-impl.so} "$base/lib/"
install -m 644 "$root/scripts/"llama_xdna2_{models,gguf,ui}.py "$share/"
touch "$share/linux-x86_64-generic"
python3 -B "$root/scripts/export-generic-catalog.py" "$root/catalog/gguf-v1.json" "$share/catalog.json"
cp "$root/LICENSE" "$licenses/olala-xdna2-LICENSE"
cp "$job/source/LICENSE" "$licenses/llama-cpp-LICENSE"
cp "$job/source/licenses/LICENSE-jsonhpp" "$licenses/"
install -m 644 "$root/docs/portable-generic-readme.txt" "$base/README.txt"
(
    cd "$base"
    find bin lib share README.txt -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$stage" -cf - "$name" |
    gzip -n > "$stage/$archive"
(cd "$stage" && sha256sum "$archive" > SHA256SUMS)
install -m 755 "$root/scripts/install-llama-xdna2.py" "$stage/install-llama-xdna2.py"
mv -T "$stage/$archive" "$job/$archive"
mv -T "$stage/install-llama-xdna2.py" "$job/install-llama-xdna2.py"
mv -T "$stage/SHA256SUMS" "$job/SHA256SUMS"
printf '%s\n' "$job/$archive"
