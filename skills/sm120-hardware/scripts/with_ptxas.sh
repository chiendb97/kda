#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# with_ptxas.sh: compile with the installed nvcc front end and another ptxas, for instance the one of a newer NVIDIA
# redistributable (https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/, archive
# cuda_nvcc-linux-x86_64-<version>-archive.tar.xz, checksum in redistrib_<toolkit>.json). It lets a probe use an
# instruction or a fix of a newer PTX version, written as inline PTX, without installing that toolkit:
#   PTXAS=/path/to/bin/ptxas [PTX_VERSION=9.5] ./with_ptxas.sh -O3 -std=c++17 -I. -gencode arch=compute_120a,code=sm_120a -o prog prog.cu
# nvcc runs the ptxas that lies beside it, so this makes a temporary copy of the toolkit's bin folder (nvcc copied, the
# rest linked) in which ptxas is a wrapper that raises the .version line of the PTX and calls $PTXAS.
# The cubin runs on the installed driver if the GPU has the instructions. PTX of the newer version is not loadable there
# (JIT needs the newer driver), so build with code=sm_..., not with a PTX-only target.
set -euo pipefail
: "${PTXAS:?set PTXAS to the ptxas binary to use}"
[ -x "$PTXAS" ] || { echo "with_ptxas.sh: $PTXAS is not executable" >&2; exit 1; }
root=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
shadow=$(mktemp -d)
trap 'rm -rf "$shadow"' EXIT
mkdir "$shadow/bin"
for entry in "$root"/*; do
  [ "$(basename "$entry")" = bin ] || ln -s "$entry" "$shadow/$(basename "$entry")"
done
for tool in "$root"/bin/*; do
  case $(basename "$tool") in
    nvcc) cp "$tool" "$shadow/bin/nvcc" ;;
    ptxas) ;;
    *) ln -s "$tool" "$shadow/bin/$(basename "$tool")" ;;
  esac
done
cat >"$shadow/bin/ptxas" <<EOF
#!/usr/bin/env bash
for arg in "\$@"; do
  case \$arg in *.ptx) [ -f "\$arg" ] && sed -i -E 's/^\.version [0-9.]+/.version ${PTX_VERSION:-9.5}/' "\$arg" ;; esac
done
exec "$(readlink -f "$PTXAS")" "\$@"
EOF
chmod +x "$shadow/bin/ptxas"
"$shadow/bin/nvcc" "$@"
