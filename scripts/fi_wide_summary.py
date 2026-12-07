"""
fi_wide_summary.py
------------------
Pivot the small_steps F-I curves from a batch run into one wide spreadsheet:
one column per ABF file, one row per current step, each cell the mean firing
rate (spike count / step duration, Hz) for that sweep.

The top rows of every column identify the recording -- ``abf_file``,
``cell_id``, ``mouse_id`` -- and the animal it came from -- ``treatment``,
``sex`` -- joined from the workbook's ``mice`` tab. The cell sheet's
``exclusion`` verdict is carried along so excluded cells are visible rather
than silently dropped.

Reads only ``batch_summary.csv`` and the ``*_cell_summary.json`` files it
names, never ABFs, so it is cheap to re-run.

Usage
-----
    python scripts/batch_intrinsic.py --sheet scripts/recordings_cells_forsberg.csv \
        --protocols small_steps --conditions control --limit 0 \
        --output-dir test_outputs/forsberg_small_steps
    python scripts/fi_wide_summary.py --tab cells_forsberg \
        --summary test_outputs/forsberg_small_steps/batch_summary.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.sheet_to_long import WORKBOOK_ID, XLSX_URL

META_ROWS = ["abf_file", "cell_id", "mouse_id", "treatment", "sex", "exclusion"]


def fi_column(summary_json: Path, currents: np.ndarray, step_pA: float):
    """Return (abf_file, {current: rate}, problems) for one block summary."""
    data = json.loads(summary_json.read_text())
    per_sweep = (data.get("fi_curve") or {}).get("per_sweep") or []
    if not per_sweep:
        return None, {}, ["no F-I per-sweep data"]

    files = {s["filename"] for s in per_sweep}
    abf = ";".join(sorted(f + ".abf" for f in files))
    rates: dict[float, float] = {}
    problems = []
    for s in per_sweep:
        amp = s["current_injection_pA"]
        # Snap to the nominal step: the command waveform is exact, but the
        # epoch table can carry float noise.
        nominal = round(amp / step_pA) * step_pA
        if abs(amp - nominal) > 0.5:
            problems.append(f"sweep {s['sweep_index']}: {amp} pA is off the {step_pA:g} pA grid")
            continue
        if nominal in rates:
            problems.append(f"sweep {s['sweep_index']}: duplicate {nominal:g} pA step")
            continue
        rates[nominal] = s["mean_firing_rate_hz"]
    off_range = sorted(set(rates) - set(currents))
    if off_range:
        problems.append(f"steps outside the table dropped: {off_range}")
    missing = sorted(set(currents) - set(rates))
    if missing:
        problems.append(f"no sweep for {len(missing)} step(s): {missing[0]:g}..{missing[-1]:g} pA")
    return abf, rates, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, required=True,
                        help="batch_summary.csv from batch_intrinsic.py")
    parser.add_argument("--tab", required=True, help="Cell tab, e.g. cells_forsberg")
    parser.add_argument("--mice-tab", default="mice")
    parser.add_argument("--workbook", default=WORKBOOK_ID)
    parser.add_argument("--condition", default="control",
                        help="Block condition to tabulate (default: control)")
    parser.add_argument("--min-pA", type=float, default=0.0)
    parser.add_argument("--max-pA", type=float, default=250.0)
    parser.add_argument("--step-pA", type=float, default=10.0)
    parser.add_argument("--out", type=Path, default=None,
                        help="Output .xlsx (default: fi_wide_<tab>.xlsx beside --summary); "
                             "a .csv copy is written alongside")
    args = parser.parse_args(argv)
    out = args.out or args.summary.parent / f"fi_wide_{args.tab}.xlsx"

    url = XLSX_URL.format(key=args.workbook)
    cells = pd.read_excel(url, sheet_name=args.tab, dtype=str).set_index("cell_id")
    mice = pd.read_excel(url, sheet_name=args.mice_tab, dtype=str)
    mice = mice.dropna(subset=["mouse_id"]).drop_duplicates("mouse_id").set_index("mouse_id")

    batch = pd.read_csv(args.summary, dtype={"cell_id": str})
    batch = batch[batch["condition"] == args.condition]
    currents = np.arange(args.min_pA, args.max_pA + args.step_pA / 2, args.step_pA)

    columns, report = [], []
    for _, row in batch.iterrows():
        cell_id = row["cell_id"]
        if "small_steps" not in str(row.get("protocols_run", "")):
            report.append((cell_id, "no small_steps file in this block"))
            continue
        if pd.isna(row.get("summary_json")) or not Path(row["summary_json"]).exists():
            report.append((cell_id, f"no summary JSON (status: {row.get('status')})"))
            continue
        abf, rates, problems = fi_column(Path(row["summary_json"]), currents, args.step_pA)
        report += [(cell_id, p) for p in problems]
        if abf is None:
            continue
        mouse_id = cells.at[cell_id, "mouse_id"] if cell_id in cells.index else np.nan
        if pd.isna(mouse_id) or mouse_id not in mice.index:
            report.append((cell_id, f"mouse {mouse_id!r} not in the {args.mice_tab} tab"))
        mouse = mice.loc[mouse_id] if mouse_id in mice.index else {}
        meta = {
            "abf_file": abf,
            "cell_id": cell_id,
            "mouse_id": mouse_id,
            "treatment": mouse.get("treatment", np.nan),
            "sex": mouse.get("sex", np.nan),
            "exclusion": cells.at[cell_id, "exclusion"] if cell_id in cells.index else np.nan,
        }
        columns.append([meta[k] for k in META_ROWS] + [rates.get(c, np.nan) for c in currents])

    index = META_ROWS + [f"{c:g}" for c in currents]
    wide = pd.DataFrame(np.array(columns, dtype=object).T, index=index)
    wide.index.name = "current_pA"

    with pd.ExcelWriter(out) as xl:
        wide.to_excel(xl, sheet_name="fi_mean_rate_hz", header=False)
    wide.to_csv(out.with_suffix(".csv"), header=False)

    print(f"Wrote {len(columns)} columns x {len(index)} rows -> {out}")
    if report:
        print(f"\n=== {len(report)} note(s) ===")
        for cell_id, msg in report:
            print(f"  {cell_id}: {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
