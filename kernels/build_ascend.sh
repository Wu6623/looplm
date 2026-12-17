#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
tmp=$(mktemp -d .build-XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
for name in teacher_gelu student_qkv student_bnsd; do
    bisheng -x asc --npu-arch=dav-2201 -O2 -fPIC -shared "$name.asc" \
        -o "$tmp/$name.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl
    mv "$tmp/$name.so" "$name.so"
done
