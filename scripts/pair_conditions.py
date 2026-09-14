"""
pair_conditions.py
------------------
Pivot the long ``batch_summary.csv`` into one row per cell, pairing two
conditions side by side with a delta for every numeric feature.

``batch_summary.csv`` is long by design -- one row per *block*, ``(cell_id,
seq)`` -- because that shape stays correct however many timepoints a cell has.
Most statistics on a paired design want the other shape: control and drug on
the same row, so a within-cell difference is one subtraction. This script does
that pivot and nothing else; it reads the batch output and never touches ABFs,
so it is cheap to re-run.

The two condition labels are arguments, not constants. ``--control``/``--drug``
default to ``control``/``apamin``, but a wash-out (``--drug wash``) or a second
blocker pairs the same way with no code change.

Output columns, per feature ``X`` in the batch summary:

    X__<control>    X__<drug>    X__delta        # delta = drug - control

Deltas are emitted only where both sides parse as numbers, so boolean columns
(``vrest__ap_detected``, ``ahp__any_window_truncated``) carry the two values
but no difference. A blank on either side yields a blank delta -- never a 0,
which would read as "measured, no drug effect".

Cells with only one of the two conditions still get a row, with the other half
blank. Dropping them would hide how much of the dataset is unpaired.

Usage
-----
    conda run --no-capture-output -n intrinsic_props python scripts/pair_conditions.py \
        --summary test_outputs/control_apamin/batch_summary.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from scripts.batch_intrinsic import CELL_LEVEL_COLUMNS

# The batch summary's feature whitelist is the single source of truth for which
# columns are measurements rather than identity; reuse it instead of restating.
FEATURE_COLUMNS = [col for col, _section, _key in CELL_LEVEL_COLUMNS]

# Per-block context worth carrying onto the paired row. ``minutes_from_first``
# is the wash-in time for the drug block and 0 for the control block, so it is
# the one honest check that the two blocks really are a before/after pair.
CONTEXT_COLUMNS = ["seq", "recorded_at", "minutes_from_first", "status", "protocols_run"]


def _numeric(value):
    """Return ``value`` as a float, or None when blank or non-numeric."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        # Booleans arrive as "True"/"False" -- real values, but not
        # subtractable. The caller emits them without a delta.
        return None


def _clean(value):
    """Normalise a cell for output: NaN and None both become blank."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return value


def pick_block(group: pd.DataFrame, condition: str):
    """Return the earliest block for a condition, plus notes on any extras.

    A wash-in gives two apamin blocks (seq=1, seq=2). Averaging them would blur
    a time course and taking the last would silently prefer the most washed-out
    one, so take the earliest and say out loud what was set aside.
    """
    matches = group[group["condition"] == condition].sort_values("seq")
    if matches.empty:
        return None, []
    chosen = matches.iloc[0]
    extras = [
        f"{condition} seq={row['seq']} not used"
        for _, row in matches.iloc[1:].iterrows()
    ]
    return chosen, extras


def pair_rows(df: pd.DataFrame, control: str, drug: str) -> pd.DataFrame:
    rows: list[dict] = []
    for cell_id, group in df.groupby("cell_id", sort=True):
        ctrl, ctrl_notes = pick_block(group, control)
        drg, drg_notes = pick_block(group, drug)
        if ctrl is None and drg is None:
            continue  # cell has neither condition; not part of this comparison

        row: dict = {
            "cell_id": cell_id,
            "has_control": ctrl is not None,
            "has_drug": drg is not None,
            "paired": ctrl is not None and drg is not None,
            "n_blocks": len(group),
        }
        for col in CONTEXT_COLUMNS:
            row[f"{col}__{control}"] = "" if ctrl is None else _clean(ctrl.get(col, ""))
            row[f"{col}__{drug}"] = "" if drg is None else _clean(drg.get(col, ""))

        for col in FEATURE_COLUMNS:
            c_raw = "" if ctrl is None else ctrl.get(col, "")
            d_raw = "" if drg is None else drg.get(col, "")
            row[f"{col}__{control}"] = _clean(c_raw)
            row[f"{col}__{drug}"] = _clean(d_raw)
            c_num, d_num = _numeric(c_raw), _numeric(d_raw)
            row[f"{col}__delta"] = (
                d_num - c_num if c_num is not None and d_num is not None else ""
            )

        row["note"] = "; ".join(ctrl_notes + drg_notes)
        rows.append(row)

    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=REPO_ROOT / "test_outputs" / "batch_summary.csv",
        help="Long batch summary to pivot (default: test_outputs/batch_summary.csv)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV (default: paired_summary.csv beside --summary)",
    )
    parser.add_argument("--control", default="control", help="Reference condition label")
    parser.add_argument("--drug", default="apamin", help="Comparison condition label")
    args = parser.parse_args(argv)

    if not args.summary.exists():
        raise SystemExit(f"Batch summary not found: {args.summary}")
    out = args.out or args.summary.parent / "paired_summary.csv"

    df = pd.read_csv(args.summary, dtype=str)
    if "condition" not in df.columns:
        raise SystemExit(
            f"{args.summary} has no 'condition' column -- a pre-block-model summary?"
        )
    df["seq"] = pd.to_numeric(df["seq"], errors="coerce").fillna(0).astype(int)

    present = set(df["condition"].dropna())
    for label in (args.control, args.drug):
        if label not in present:
            print(
                f"warning: no rows with condition={label!r}; "
                f"summary contains {sorted(present)}"
            )

    paired = pair_rows(df, args.control, args.drug)
    if paired.empty:
        raise SystemExit(f"No cells carry condition {args.control!r} or {args.drug!r}.")

    paired.to_csv(out, index=False)

    n_both = int(paired["paired"].sum())
    n_ctrl_only = int((paired["has_control"] & ~paired["has_drug"]).sum())
    n_drug_only = int((~paired["has_control"] & paired["has_drug"]).sum())
    print(f"Wrote {out}")
    print(f"  {len(paired)} cells  |  {len(paired.columns)} columns")
    print(f"    paired ({args.control} + {args.drug}): {n_both}")
    print(f"    {args.control} only: {n_ctrl_only}")
    print(f"    {args.drug} only: {n_drug_only}")

    # A cell can have both conditions in the manifest and still yield no
    # comparison: an apamin block of nothing but SK_VC has no analyzer, so it
    # is "paired" yet every delta is blank. Counting it silently would overstate
    # how much of the dataset actually supports a within-cell test.
    both_mask = paired["paired"]
    for label, col in ((args.control, f"status__{args.control}"), (args.drug, f"status__{args.drug}")):
        if col not in paired.columns:
            continue
        unusable = paired.loc[
            both_mask & paired[col].astype(str).str.startswith("skipped"), "cell_id"
        ]
        if len(unusable):
            print(
                f"      of these, {len(unusable)} have no analyzable {label} "
                f"block (all deltas blank): {', '.join(unusable)}"
            )

    notes = paired.loc[paired["note"].astype(str).str.strip() != "", ["cell_id", "note"]]
    if not notes.empty:
        print(f"\n  {len(notes)} cell(s) with extra blocks not used:")
        for _, r in notes.iterrows():
            print(f"    {r['cell_id']}  {r['note']}")

    # Coverage per feature. A column blank for every paired cell means the
    # protocol was never run in one condition -- free_run has no apamin column
    # in the sheet, so every vrest__* delta is blank by construction.
    if n_both:
        both = paired[paired["paired"]]
        empty = [
            col
            for col in FEATURE_COLUMNS
            if both[f"{col}__delta"].astype(str).str.strip().eq("").all()
        ]
        if empty:
            print(f"\n  {len(empty)} feature(s) with no delta in any paired cell:")
            for col in empty:
                print(f"    {col}")

        # Median within-cell change, the headline the pivot exists to produce.
        print(f"\n  median within-cell change ({args.drug} - {args.control}):")
        for col in FEATURE_COLUMNS:
            vals = pd.to_numeric(both[f"{col}__delta"], errors="coerce").dropna()
            if len(vals) >= 3:
                print(f"    {col:<45} {vals.median():>10.3f}   (n={len(vals)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
