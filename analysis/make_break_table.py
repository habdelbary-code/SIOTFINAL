"""Print the 2D break lookup table (fatigue x cognitive load) using the live break logic.

Run: python analysis/make_break_table.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from app import config  # noqa: E402
from app.processing import break_logic as bl  # noqa: E402

OUT = REPO_ROOT / "analysis" / "results" / "break_table.json"


def main() -> None:
    table = bl.break_table()
    lo, hi = config.BREAK_LOAD_LOW_BELOW, config.BREAK_LOAD_HIGH_ABOVE
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "script": "analysis/make_break_table.py", "source": "app/config.BREAK_TABLE (Hanzada, 2026-11-25)",
        "row": "fatigue at the start of the work block; the row at or below it is used",
        "load_bands": {"low": f"< {lo:g}", "moderate": f"{lo:g}-{hi:g}", "high": f"> {hi:g}"},
        "fatigue_slope_per_min_for_block_start": bl.fatigue_slope(),
        "minutes": {str(f): row for f, row in table.items()}}, indent=2), encoding="utf-8")
    print(f"| Fatigue at start of block | Low load (<{lo:g}) | Moderate ({lo:g}-{hi:g}) | High (>{hi:g}) "
          "| Break length |\n|---|---|---|---|---|")
    for f, r in table.items():
        print(f"| {f} | {r['low']} | {r['moderate']} | {r['high']} | {r['break']} min |")
    print(f"\nSaved {OUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
