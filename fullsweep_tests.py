"""Run the full test suite and print a plain-English report of every test.

Run: python fullsweep_tests.py   (--out FILE.txt to also save the report)
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent
TESTS_DIR = REPO_ROOT / "tests"
WIDTH = 78


class Collector:
    """pytest plugin that records each test's outcome instead of printing pytest's own output."""

    def __init__(self) -> None:
        self.items: list = []
        self.results: dict[str, dict] = {}

    def pytest_collection_modifyitems(self, session, config, items) -> None:
        self.items = list(items)

    def pytest_runtest_logreport(self, report) -> None:
        r = self.results.setdefault(report.nodeid, {"outcome": "PASS", "seconds": 0.0, "reason": ""})
        r["seconds"] += report.duration
        if report.failed:
            r["outcome"] = "FAIL" if report.when == "call" else "ERROR"
            lines = [ln[1:].strip() for ln in report.longreprtext.splitlines() if ln.startswith("E ")]
            r["reason"] = " ".join(lines)[:300] or report.longreprtext.strip().splitlines()[-1][:300]
        elif report.skipped and r["outcome"] == "PASS":
            r["outcome"] = "SKIP"
            r["reason"] = str(report.longrepr[-1]) if isinstance(report.longrepr, tuple) else ""


def readable(name: str) -> str:
    """test_shown_load_is_a_causal_moving_average -> 'Shown load is a causal moving average'."""
    base, _, params = name.partition("[")
    text = base.removeprefix("test_").replace("_", " ")
    text = text[:1].upper() + text[1:]
    return f"{text} [{params}" if params else text


def first_line(doc: str | None) -> str:
    return " ".join((doc or "").strip().split("\n\n")[0].split()) if doc else ""


def in_venv() -> bool:
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def build_report(col: Collector, seconds: float) -> tuple[list[str], bool]:
    out: list[str] = []
    rule = "=" * WIDTH
    out += [rule, "FULL TEST SWEEP: Sensing & IoT coursework (DESE71003)", rule,
            f"Run at     {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
            f"Python     {platform.python_version()} ({'project venv' if in_venv() else 'WARNING: not in a venv'})",
            f"Tests from {TESTS_DIR.relative_to(REPO_ROOT)}/  (synthetic data only)", ""]

    by_file: dict[Path, list] = {}
    for item in col.items:
        by_file.setdefault(Path(item.path), []).append(item)

    summary, all_ok = [], True
    for k, (path, items) in enumerate(sorted(by_file.items()), 1):
        module = items[0].module
        title = path.stem.removeprefix("test_").replace("_", " ").capitalize()
        out.append(f"[{k}/{len(by_file)}] {title}  ({path.relative_to(REPO_ROOT)})")
        what = first_line(module.__doc__)
        if what:
            out.append(f"    What it checks: {what}")
        passed = 0
        for item in items:
            r = col.results.get(item.nodeid, {"outcome": "NOT RUN", "seconds": 0.0, "reason": ""})
            label = first_line(getattr(item.function, "__doc__", None)) or readable(item.name)
            out.append(f"    {r['outcome']:<5}  {label}  ({r['seconds']:.2f} s)")
            if r["outcome"] in ("PASS", "SKIP"):
                passed += r["outcome"] == "PASS"
            else:
                all_ok = False
            if r["reason"]:
                out.append(f"           Reason: {r['reason']}")
        failed = sum(col.results.get(i.nodeid, {}).get("outcome") in ("FAIL", "ERROR", None) for i in items)
        out.append(f"    -> {passed}/{len(items)} passed\n")
        summary.append((title, len(items), passed, failed))

    total = sum(s[1] for s in summary)
    total_pass = sum(s[2] for s in summary)
    total_fail = sum(s[3] for s in summary)
    out += [rule, "SUMMARY", rule, f"{'Test file':<34}{'Tests':>7}{'Passed':>8}{'Failed':>8}", "-" * 57]
    out += [f"{t[:33]:<34}{n:>7}{p:>8}{f:>8}" for t, n, p, f in summary]
    out += ["-" * 57, f"{'TOTAL':<34}{total:>7}{total_pass:>8}{total_fail:>8}", ""]
    if not total:
        out.append("RESULT: NO TESTS RAN (see the message below)")
    elif all_ok:
        out.append(f"RESULT: ALL {total} TESTS PASSED in {seconds:.1f} s")
    else:
        out.append(f"RESULT: {total_fail} OF {total} TESTS FAILED (see 'Reason' lines above)")
    out.append(rule)
    return out, all_ok and bool(total)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, help="also save the report to this text file")
    args = ap.parse_args()

    col = Collector()
    t0 = time.time()
    # -p no:terminal: hide pytest's own output (this script prints its own report);
    # -p no:cacheprovider: don't write a .pytest_cache folder.
    code = pytest.main([str(TESTS_DIR), "-p", "no:terminal", "-p", "no:cacheprovider"], plugins=[col])
    report, ok = build_report(col, time.time() - t0)
    if code not in (0, 1):                      # usage/collection error: say so plainly
        report.append(f"pytest could not run the tests (exit code {int(code)}). Check that the venv is active "
                      "and the requirements are installed; `python -m pytest tests` shows the full error.")
    text = "\n".join(report)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Report saved to {args.out}")
    return 0 if ok and code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
