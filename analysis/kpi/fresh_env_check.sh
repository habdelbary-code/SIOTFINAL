#!/bin/bash
# Run the test suite in a brand-new venv built only from the two requirements files (reproducibility check).
# Run (repo root): bash analysis/kpi/fresh_env_check.sh /tmp/siot-fresh-venv /path/outside/repo/kpi9
set -u
VENV="${1:?venv path}"; OUT="${2:?output folder}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-python3.12}"                 # README: Python 3.12
[ -e "$VENV" ] && { echo "refusing: $VENV already exists"; exit 2; }
mkdir -p "$OUT"
t0=$(date +%s)
"$PY" -m venv "$VENV" || exit 3
"$VENV/bin/python" -m pip install --upgrade pip >"$OUT/pip_install.log" 2>&1
"$VENV/bin/python" -m pip install -r "$REPO/app/requirements.txt" -r "$REPO/requirements-dev.txt" >>"$OUT/pip_install.log" 2>&1
pip_rc=$?
t1=$(date +%s)
cd "$REPO" && "$VENV/bin/python" fullsweep_tests.py --out "$OUT/fullsweep_report.txt" >/dev/null 2>&1
test_rc=$?
t2=$(date +%s)
"$VENV/bin/python" - "$OUT" "$pip_rc" "$test_rc" "$((t1-t0))" "$((t2-t1))" "$VENV" <<'EOF'
import json, platform, re, sys
from pathlib import Path
out, pip_rc, test_rc, t_inst, t_test, venv = sys.argv[1:]
rep = (Path(out) / "fullsweep_report.txt").read_text() if (Path(out) / "fullsweep_report.txt").exists() else ""
m = re.search(r"TOTAL\s+(\d+)\s+(\d+)\s+(\d+)", rep)
fails = [l.strip() for l in rep.splitlines() if l.strip().startswith(("FAIL", "ERROR"))]
reasons = [l.strip() for l in rep.splitlines() if l.strip().startswith("Reason:")]
res = {"fresh_venv": True, "venv_path": venv, "python": platform.python_version(),
       "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
       "pip_install_exit_code": int(pip_rc), "install_duration_s": int(t_inst),
       "tests_total": int(m.group(1)) if m else None, "tests_passed": int(m.group(2)) if m else None,
       "tests_failed": int(m.group(3)) if m else None, "tests_exit_code": int(test_rc),
       "duration_s": int(t_test), "failures": fails, "failure_reasons": reasons}
(Path(out) / "kpi9_venv.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
EOF
