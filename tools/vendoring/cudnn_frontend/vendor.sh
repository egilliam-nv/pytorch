#!/usr/bin/env bash
# Vendor the cuDNN frontend's Python SDPA provider into torch/_vendor/cudnn_frontend.
#
# The pin is the third_party/cudnn_frontend submodule, which also supplies the
# C++ headers torch builds against and the sources of the provider's native
# extension (cmake/External/cudnn_frontend_python.cmake). To bump the vendored
# copy, move the submodule and re-run this script.
#
# Usage:
#   tools/vendoring/cudnn_frontend/vendor.sh          # re-export into torch/_vendor/cudnn_frontend
#   tools/vendoring/cudnn_frontend/vendor.sh --check  # re-export into a tempdir and diff, no writes
#
# The frontend owns the exporter (scripts/export_vendored_subset.py). It copies
# the modules reachable from cudnn.torch, plus all of cudnn.sdpa (the FROST
# engines and kernel templates, which imports alone don't reach; they serve
# only where the CuTe DSL runtime is installed), and renames, in the copy, the package
# (cudnn -> torch._vendor.cudnn_frontend), the torch.library namespace
# (cudnn -> torch_vendor_cudnn) and the on-disk cache directories, so the copy
# can share a process with a pip-installed nvidia-cudnn-frontend. The
# extension is built with its own nanobind domain for the same reason.
#
# With --check a nonzero exit means the committed copy differs from what the
# pinned submodule produces (a hand edit, or a submodule bump without a
# re-export).

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../../.." && pwd)
FRONTEND="$REPO_ROOT/third_party/cudnn_frontend"
EXPORTER="$FRONTEND/scripts/export_vendored_subset.py"
DEST="$REPO_ROOT/torch/_vendor/cudnn_frontend"
PYTHON=${PYTHON:-python3}

CHECK=0
case "${1:-}" in
    "") ;;
    --check) CHECK=1 ;;
    *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

if [[ ! -f "$EXPORTER" ]]; then
    echo "error: $EXPORTER not found; run: git submodule update --init third_party/cudnn_frontend" >&2
    exit 1
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

"$PYTHON" "$EXPORTER" \
    --out "$WORK" \
    --root torch._vendor.cudnn_frontend \
    --op-namespace torch_vendor_cudnn \
    --cache-name torch_vendor_cudnn_frontend \
    --entry cudnn.torch \
    --follow cudnn.sdpa > "$WORK/export.json"

RENDERED="$WORK/torch/_vendor/cudnn_frontend"
cp "$FRONTEND/LICENSE.txt" "$RENDERED/LICENSE.txt"
cp "$FRONTEND/LICENSE-MIT.txt" "$RENDERED/LICENSE-MIT.txt"
COMMIT=$(git -C "$FRONTEND" rev-parse HEAD)
printf '%s\n' "$COMMIT" > "$RENDERED/UPSTREAM_COMMIT"

if [[ $CHECK -eq 1 ]]; then
    # The native extension is a build artifact, never committed.
    if diff -r -x '_compiled_module*' -x __pycache__ "$RENDERED" "$DEST"; then
        echo "torch/_vendor/cudnn_frontend matches third_party/cudnn_frontend at $COMMIT"
    else
        echo "error: torch/_vendor/cudnn_frontend is out of date; re-run $0" >&2
        exit 1
    fi
else
    rm -rf "$DEST"
    mkdir -p "$(dirname "$DEST")"
    cp -r "$RENDERED" "$DEST"
    echo "vendored $(find "$DEST" -name '*.py' | wc -l) modules from third_party/cudnn_frontend at $COMMIT"
    # The copy's FROST kernels run only with a CuTe DSL in this range (the
    # frontend's floor and the newest version its release was tested with);
    # torch/nn/attention/_cudnn.py reads it from the copy at run time.
    BUFFERS="$DEST/frost/buffers.py" "$PYTHON" - <<'PY'
import ast, os, pathlib
src = pathlib.Path(os.environ["BUFFERS"]).read_text()
values = {t.id: ast.literal_eval(n.value) for n in ast.parse(src).body if isinstance(n, ast.Assign) for t in n.targets
          if isinstance(t, ast.Name) and t.id in ("CUTEDSL_MIN_VERSION", "CUTEDSL_TESTED_VERSION")}
print("tested CuTe DSL range: nvidia-cutlass-dsl", ".".join(map(str, values["CUTEDSL_MIN_VERSION"])), "to",
      ".".join(map(str, values["CUTEDSL_TESTED_VERSION"])) + ".x")
PY
fi
