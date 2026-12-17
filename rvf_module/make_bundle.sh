#!/usr/bin/env bash
# Assemble the RVF bundle from a build dir:  make_bundle.sh <build-dir> <dest>
#   <dest>/module.yaml, <dest>/librvf_module.so, <dest>/lib/ (non-system deps)
# Run inside the RVF container (the environment the bundle must load in).
set -euo pipefail
build=${1:?usage: make_bundle.sh <build-dir> <dest>}
dest=${2:?usage: make_bundle.sh <build-dir> <dest>}
here=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$dest/lib"
# Debug info is ~150 MB of the plugin; keep it in the build dir, not the bundle.
strip --strip-debug -o "$dest/librvf_module.so" "$build/librvf_module.so"
cp "$here/module.yaml" "$dest/"
[ -d "$here/calib" ] && cp -r "$here/calib" "$dest/"

# Boost is the only non-glibc/libstdc++ dependency; ship it so the bundle does
# not depend on the RVF image keeping the same Boost.
# On a rebuild into an existing bundle, ldd already resolves them in $dest/lib
# ($ORIGIN/lib rpath): nothing to copy then.
ldd "$dest/librvf_module.so" | awk '/libboost_/ {print $3}' | while read -r so; do
  [ "$(realpath "$so")" = "$(realpath -m "$dest/lib/$(basename "$so")")" ] && continue
  cp -L "$so" "$dest/lib/"
done
echo "bundle: $dest"
ldd "$dest/librvf_module.so" | grep -E "not found|boost" || true
