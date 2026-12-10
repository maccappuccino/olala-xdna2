#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
job=$(realpath -m -- "${1:?supply a package output directory under .work}")
[[ $job == "$root/.work/"* ]] || { printf 'Output must be under .work\n' >&2; exit 2; }
mode=${2:---models}
[[ $# -le 2 && ( $mode == --models || $mode == --ui ) ]] || exit 2
version=v0.1.2-alpha
name=olala-xdna2-${version#v}-linux-x86_64-krackan
build="$root/.work/portable-${version#v}-resident"
source="$build/$name"
mkdir -p "$job"
stage=$(mktemp -d "$job/.stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

(cd "$source" && sha256sum --strict -c SHA256SUMS)
cp -a "$source" "$stage/$name"
install -m 644 "$root/docs/portable-safe2-readme.txt" "$stage/$name/README.txt"
bash "$root/scripts/stage-portable-resident.sh" "$stage/$name" "$build"
share="$stage/$name/share/llama-xdna2"
mkdir "$share"
install -m 644 "$root/scripts/"llama_xdna2_{models,gguf}.py "$share/"
install -m 644 "$root/catalog/gguf-v1.json" "$share/catalog.json"
variant=models
if [[ $mode == --ui ]]; then
    install -m 644 "$root/scripts/llama_xdna2_ui.py" "$share/"
    variant=ui
fi
(
    cd "$stage/$name"
    find bin lib share README.txt -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
archive=llama-xdna2-$version-$variant-linux-x86_64-krackan.tar.gz
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$stage" -cf - "$name" |
    gzip -n > "$stage/$archive"
(cd "$stage" && sha256sum "$archive" > SHA256SUMS)
install -m 755 "$root/scripts/install-llama-xdna2.py" "$stage/install-llama-xdna2.py"
mv -T "$stage/$archive" "$job/$archive"
mv -T "$stage/install-llama-xdna2.py" "$job/install-llama-xdna2.py"
mv -T "$stage/SHA256SUMS" "$job/SHA256SUMS"
printf '%s\n' "$job/$archive"
