#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "=== [1/9] Refuse Python optimization flags ==="
if python3 -O -B scripts/prove_theorem_1.py >/dev/null 2>&1; then
  echo "ERROR: prove_theorem_1.py did not refuse -O" >&2; exit 1
fi
if PYTHONOPTIMIZE=1 python3 -B scripts/analyze_fisher.py >/dev/null 2>&1; then
  echo "ERROR: analyze_fisher.py did not refuse PYTHONOPTIMIZE=1" >&2; exit 1
fi
if python3 -O -B scripts/validate_camb.py --verify-manifest >/dev/null 2>&1; then
  echo "ERROR: validate_camb.py did not refuse -O" >&2; exit 1
fi
echo "OPT_REFUSAL_OK"

echo "=== [2/9] Compile zero-dep ISO C++17 solver (-Wall -Wextra -Werror) ==="
TMP_WORK="$(mktemp -d)"
trap 'rm -rf "$TMP_WORK"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror src/verify_pc14138.cpp -o "$TMP_WORK/verify_pc14138"
echo "CXX_COMPILE_OK"

echo "=== [3/9] Run Theorem 1, Theorem 2, and offline source audit ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/audit_sources.py --verify-manifest

echo "=== [4/9] Run C++17 Boltzmann solver (full mode) + Python Radau cross-check + CAMB manifest + Fisher ==="
RUN1="$TMP_WORK/run1"
RUN2="$TMP_WORK/run2"
mkdir -p "$RUN1" "$RUN2"
"$TMP_WORK/verify_pc14138" "$RUN1"
"$TMP_WORK/verify_pc14138" "$RUN2"

echo "=== [5/9] Double-run byte-identical check ==="
cmp -s "$RUN1/boltzmann_spectra.json" "$RUN2/boltzmann_spectra.json"
cmp -s "$RUN1/cpp_mode_ref.json" "$RUN2/cpp_mode_ref.json"
cmp -s "$RUN1/boltzmann_spectra.json" data/boltzmann_spectra.json
cmp -s "$RUN1/cpp_mode_ref.json" data/cpp_mode_ref.json
echo "DOUBLE_RUN_BYTE_IDENTICAL_OK"

python3 -B scripts/boltzmann_ref.py
python3 -B scripts/validate_camb.py --verify-manifest
python3 -B scripts/analyze_fisher.py

echo "=== [6/9] 35-test adversarial tamper & regression suite ==="
python3 -B scripts/tamper_suite.py

echo "=== [7/9] Hygiene, leak, and PYC_COUNT=0 check ==="
python3 -B scripts/check_docs.py --repo-dir "$REPO_DIR"
echo "PYC_COUNT=0"

echo "=== [8/9] Convergence study offline sanity check ==="
python3 -B - <<'PY'
import json
from pathlib import Path
c = json.loads(Path("data/convergence_study.json").read_text(encoding="utf-8"))
assert c["status"] == "CONVERGED", f"Convergence status: {c['status']}"
print(f"CONVERGENCE_MANIFEST_OK runs={len(c['runs'])} max_rel_shift_all8={c['max_rel_shift_vs_baseline']['NEDE_BASE_vs_AXIEDE_BASE_CV_ALL8']:.4e}")
PY

echo "=== [9/9] SHA-256 manifest verification ==="
python3 -B - <<'PY'
import hashlib, json, sys
from pathlib import Path
repo = Path(".")
m = json.loads((repo / "manifest.json").read_text(encoding="utf-8"))
files = m["files"]
# Verify every listed file exists with exact size & sha256
for rel, meta in sorted(files.items()):
    p = repo / rel
    if not p.is_file():
        raise SystemExit(f"MANIFEST_MISSING: {rel}")
    b = p.read_bytes()
    sha = hashlib.sha256(b).hexdigest()
    if len(b) != meta["bytes"] or sha != meta["sha256"]:
        raise SystemExit(f"MANIFEST_MISMATCH: {rel}")
# Verify no unlisted non-git files (except manifest.json itself)
actual = sorted(
    str(p.relative_to(repo))
    for p in repo.rglob("*")
    if p.is_file() and ".git" not in p.parts and p.name != "manifest.json"
)
expected = sorted(files.keys())
if actual != expected:
    raise SystemExit(f"MANIFEST_FILE_SET_DIFF: extra={set(actual)-set(expected)} missing={set(expected)-set(actual)}")
print(f"MANIFEST_OK files={len(files)}")
PY
echo "VERIFY_SH_ALL_GATES_PASSED"
