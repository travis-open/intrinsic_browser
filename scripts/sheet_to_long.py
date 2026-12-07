"""
sheet_to_long.py
----------------
Convert the wide cell sheet (one row per cell, one column per protocol) into
the long ``recordings`` manifest (one row per ABF file) that
``batch_intrinsic.py`` consumes.

The wide layout has no slot for a repeated measurement: ``ramp_file`` holds one
filename, so a cell measured before and after a drug cannot be expressed. The
long layout keys every recording by ``(cell_id, seq)`` -- the *block* -- and
labels it with a free-text ``condition``. Drug identity is data, never schema,
so a new drug (or a third, or a wash-in time course) needs no code change here
and none in the batch driver.

What the conversion does
------------------------
* Each populated ``*_file`` column becomes one row, mapped through
  ``WIDE_COLUMN_MAP`` to a ``(protocol, condition, seq)`` triple. The existing
  ``*_apamin_*`` columns -- which no code has ever read -- become
  ``condition=apamin, seq=1`` rows.
* A tab listed in ``TAB_PROFILES`` uses its own column map instead, whose
  conditions are templates over the row. ``cells_buffer_loading`` maps
  ``*_file`` to ``{internal}_mid`` (seq 0) and ``*_late_file`` to
  ``{internal}_late`` (seq 1), giving ``EGTA_mid``, ``BAPTA_late`` and so on.
* Each entry is resolved to a filename by ``build_filename``. Two conventions
  coexist in the workbook, chosen per *row*: a full ``*.abf`` name, or a bare
  file index expanded against that row's ``file_name_header``.
* Bracketed multi-file cells (``"[a.abf, b.abf]"``, sometimes with trailing
  whitespace) are *expanded* into one row each. The old pipeline dropped these
  outright; here nothing is silently lost, and a genuine duplicate protocol
  within a block is reported by the batch driver's validation.
* ``SK_VC`` rows are emitted even though no analyzer exists for them. The batch
  reports them as ``no analyzer`` -- visible, rather than quietly absent.

Cell- and animal-level metadata are deliberately *not* folded in: they stay in
their own tables (``cells``, ``mice``) and are joined by key downstream.

Usage
-----
    # straight from the workbook, by tab name
    # -> scripts/recordings_cells_cisplatin.csv
    conda run --no-capture-output -n intrinsic_props python scripts/sheet_to_long.py \
        --tab cells_cisplatin

    # or from a local export, which also works offline
    # -> scripts/recordings.csv
    conda run --no-capture-output -n intrinsic_props python scripts/sheet_to_long.py \
        --sheet scripts/cells_forsberg.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd


# wide column -> (protocol, condition, seq)
# seq orders blocks within a cell; condition names them. Both are free to grow:
# a wash column would be ("ramp", "wash", 2), a second drug ("ramp", "ttx", 3).
WIDE_COLUMN_MAP = {
    "free_run_file": ("free_run", "control", 0),
    "hyperpol_file": ("hyperpol", "control", 0),
    "small_steps_file": ("small_steps", "control", 0),
    "ramp_file": ("ramp", "control", 0),
    "sagIh_file": ("sagIh", "control", 0),
    "SK_VC_file": ("SK_VC", "control", 0),
    "small_steps_apamin_file": ("small_steps", "apamin", 1),
    "ramp_apamin_file": ("ramp", "apamin", 1),
    "hyperpol_apamin_file": ("hyperpol", "apamin", 1),
    "sagIh_apamin_file": ("sagIh", "apamin", 1),
    "SK_VC_apamin_file": ("SK_VC", "apamin", 1),
}

# Per-tab column maps, for tabs whose conditions are not the control/apamin
# pair. Same shape as WIDE_COLUMN_MAP, except the condition is a template
# filled from that row's own columns (``str.format_map``), so the label can
# come from the data -- e.g. which internal solution the cell was loaded with.
# ``drug`` is likewise a template for the passthrough column. A tab with no
# entry here uses WIDE_COLUMN_MAP unchanged.
TAB_PROFILES = {
    "cells_buffer_loading": {
        "columns": {
            "small_steps_file": ("small_steps", "{internal}_mid", 0),
            "ramp_file": ("ramp", "{internal}_mid", 0),
            "small_steps_late_file": ("small_steps", "{internal}_late", 1),
            "ramp_late_file": ("ramp", "{internal}_late", 1),
        },
        "drug": "{internal}",
    },
}

# Optional wide column holding the shared filename prefix for a row. Absent
# from the older tabs, which spell every filename out in full.
HEADER_COLUMN = "file_name_header"

# A bare file index, tolerating the trailing ".0" that a mixed-type column can
# pick up on the round trip through Excel.
INDEX_RE = re.compile(r"\d+(?:\.0)?")

# The live workbook. The xlsx endpoint -- rather than ``export?format=csv&gid=``
# -- lets a tab be chosen by name and sidesteps the CSV endpoint's redirect
# caching, the same reasoning the aggregation notebooks record.
WORKBOOK_ID = "1ja0srW9ut32qgVTGo8S9QUov1KxRvyKNUySP9Rx-uOM"
XLSX_URL = "https://docs.google.com/spreadsheet/ccc?key={key}&output=xlsx"

# condition -> drug label written into the long sheet. Passthrough only; no
# code interprets it.
CONDITION_DRUG = {"control": "", "apamin": "apamin"}

# Display/sort order for protocols in the generated sheet. Purely cosmetic --
# the batch driver imposes its own execution order.
PROTOCOL_SORT = ["small_steps", "ramp", "sagIh", "hyperpol", "free_run", "SK_VC"]

LONG_COLUMNS = [
    "cell_id",
    "abf_folder",
    "abf_file",
    "protocol",
    "condition",
    "seq",
    "drug",
    "concentration",
    "exclude",
    "notes",
]


def _blank(value) -> bool:
    return (
        value is None
        or (isinstance(value, float) and pd.isna(value))
        or str(value).strip() == ""
    )


def split_files(value: str) -> list[str]:
    """Split a ``*_file`` cell into individual entries.

    Handles the bracketed-list convention used for apamin pairs,
    ``"[a.abf, b.abf]"`` or ``"[8, 9]"``, including the trailing spaces that
    appear in the real sheet. A plain single entry comes back as a one-element
    list.
    """
    val = str(value).strip().strip("[]").strip()
    return [part.strip() for part in val.split(",") if part.strip()]


def build_filename(value: str, header: str) -> str:
    """Resolve one ``*_file`` entry to an ABF filename.

    Two conventions coexist in the workbook, chosen per *row* by whether that
    row carries a ``file_name_header``:

    * full name -- ``"2026_06_07_0092.abf"``, used by ``cells_forsberg``, which
      has no header column at all.
    * header + index -- header ``"2026_07_31_"`` and ``0`` give
      ``"2026_07_31_0000.abf"``, used by ``cells_cisplatin`` and
      ``cells_std_acsf``, where one prefix is shared by a day of recordings.

    The header is an opaque literal prefix, not a date -- ``RDG_2026_08_05_``
    and ``Elder_2026_08_07_`` are both real -- so it is concatenated verbatim
    and no separator is invented.

    An entry that already names a file wins over the header, so a row is free
    to mix the two. Anything else raises ``ValueError``; the caller supplies the
    row context.
    """
    text = str(value).strip()
    if text.lower().endswith(".abf"):
        return text
    if INDEX_RE.fullmatch(text):
        if not header:
            raise ValueError(f"file index {text!r} but the row has no {HEADER_COLUMN}")
        return f"{header}{int(float(text)):04d}.abf"
    raise ValueError(f"{text!r} is neither an .abf filename nor a file index")


class _RowValues(dict):
    """Row lookup for condition templates: a blank or absent column is an error.

    ``"{internal}_mid"`` on a row with no internal must not quietly become
    ``"_mid"`` -- that would pool the cell under a label nobody chose.
    """

    def __missing__(self, key):
        raise ValueError(f"condition template needs column {key!r}, which is blank")


def _fill(template: str, row: pd.Series) -> str:
    values = _RowValues(
        {k: str(v).strip() for k, v in row.items() if not _blank(v)}
    )
    return template.format_map(values)


def wide_to_long(
    sheet: pd.DataFrame,
    column_map: dict = WIDE_COLUMN_MAP,
    drug_template: str | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, str, str]]]:
    """Expand the wide cell sheet into one row per ABF file.

    ``column_map`` defaults to WIDE_COLUMN_MAP; a TAB_PROFILES entry passes its
    own, whose condition strings are templates over the row's columns. Without
    ``drug_template`` the drug comes from CONDITION_DRUG, as before.

    Returns the long frame plus a list of ``(cell_id, column, reason)`` for
    entries that could not be resolved to a filename or condition. Those are
    skipped rather than fatal: one malformed cell should not cost you the rest
    of the sheet, and the caller prints them.
    """
    known = [c for c in column_map if c in sheet.columns]
    if not known:
        raise SystemExit(
            f"Sheet has none of the known protocol columns: {sorted(column_map)}"
        )

    rows: list[dict] = []
    unresolved: list[tuple[str, str, str]] = []
    for _, row in sheet.iterrows():
        cell_id = "" if _blank(row.get("cell_id")) else str(row["cell_id"]).strip()
        if not cell_id:
            continue
        abf_folder = (
            "" if _blank(row.get("abf_folder")) else str(row["abf_folder"]).strip()
        )
        header = (
            "" if _blank(row.get(HEADER_COLUMN)) else str(row[HEADER_COLUMN]).strip()
        )

        # The wide sheet's per-cell `exclusion` is a QC verdict on the whole
        # cell; carry it into `notes` so it stays visible. It is deliberately
        # NOT copied into `exclude` -- dropping a whole cell silently on a note
        # like "sag" would be a surprise. Set `exclude` by hand to skip a row.
        cell_note = "" if _blank(row.get("notes")) else str(row["notes"]).strip()
        exclusion = (
            "" if _blank(row.get("exclusion")) else str(row["exclusion"]).strip()
        )
        parts = [p for p in (cell_note, f"exclusion: {exclusion}" if exclusion else "") if p]
        note = "; ".join(parts)

        for column in known:
            raw = row.get(column)
            if _blank(raw):
                continue
            protocol, condition_template, seq = column_map[column]
            try:
                condition = _fill(condition_template, row)
                drug = (
                    _fill(drug_template, row)
                    if drug_template is not None
                    else CONDITION_DRUG.get(condition, "")
                )
            except ValueError as exc:
                unresolved.append((cell_id, column, str(exc)))
                continue
            for entry in split_files(raw):
                try:
                    abf_file = build_filename(entry, header)
                except ValueError as exc:
                    unresolved.append((cell_id, column, str(exc)))
                    continue
                rows.append(
                    {
                        "cell_id": cell_id,
                        "abf_folder": abf_folder,
                        "abf_file": abf_file,
                        "protocol": protocol,
                        "condition": condition,
                        "seq": seq,
                        "drug": drug,
                        "concentration": "",
                        "exclude": "",
                        "notes": note,
                    }
                )

    long_df = pd.DataFrame(rows, columns=LONG_COLUMNS)
    if long_df.empty:
        return long_df, unresolved

    rank = {p: i for i, p in enumerate(PROTOCOL_SORT)}
    long_df = (
        long_df.assign(_p=long_df["protocol"].map(lambda p: rank.get(p, 99)))
        .sort_values(["cell_id", "seq", "_p", "abf_file"])
        .drop(columns="_p")
    )
    return long_df.reset_index(drop=True), unresolved


def _path_exists(path: Path, attempts: int = 4, delay_s: float = 0.4) -> bool:
    """``Path.exists()`` tolerant of Box Drive's transient WinError 1006.

    Scanning hundreds of Box-synced files back to back occasionally hits "The
    volume for a file has been externally altered" on an otherwise perfectly
    fine file -- a virtual-filesystem hiccup, not a real I/O error. A short
    retry clears it without masking a genuine missing file (which raises no
    exception at all; ``.exists()`` just returns False for those).
    """
    for attempt in range(attempts):
        try:
            return path.exists()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay_s)
    return False  # unreachable; keeps type checkers happy


def missing_files(long_df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return ``(cell_id, path)`` for every manifest row whose ABF is absent.

    ``batch_intrinsic.py --validate-only`` checks existence too, but only for
    protocols that have an analyzer *and* were requested, so ``SK_VC`` rows are
    never covered there. Checking at conversion time catches a mistyped file
    index while the sheet is still in front of you.
    """
    missing: list[tuple[str, str]] = []
    for _, row in long_df.iterrows():
        folder, name = row["abf_folder"], row["abf_file"]
        if not folder:
            missing.append((row["cell_id"], f"<blank abf_folder>\\{name}"))
        elif not _path_exists(Path(folder) / name):
            missing.append((row["cell_id"], str(Path(folder) / name)))
    return missing


def default_stem(tab: str | None) -> str:
    """Manifest filename stem to use when ``--out`` is not given.

    Each tab gets its own manifest, so converting one never silently
    overwrites another's -- the tabs are separate experiments, not revisions
    of one dataset. ``--sheet`` keeps the historical ``recordings.csv``, a
    local export having no tab name to key on.

    A tab name is a workbook label rather than a filename, so anything outside
    ``[A-Za-z0-9._-]`` is folded to an underscore before it reaches a path.
    """
    if not tab:
        return "recordings"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", tab).strip("._-")
    return f"recordings_{safe}" if safe else "recordings"


def load_sheet(args: argparse.Namespace) -> pd.DataFrame:
    """Read the wide sheet from the live workbook or from a local export."""
    if args.tab:
        url = XLSX_URL.format(key=args.workbook)
        print(f"Reading tab {args.tab!r} from the workbook...")
        try:
            return pd.read_excel(url, sheet_name=args.tab, dtype=str)
        except ValueError as exc:  # unknown tab name
            raise SystemExit(f"Could not read tab {args.tab!r}: {exc}")
    if not args.sheet.exists():
        raise SystemExit(f"Sheet not found: {args.sheet}")
    return pd.read_csv(args.sheet, dtype=str)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--tab",
        help="Workbook tab to fetch and convert, e.g. cells_cisplatin",
    )
    source.add_argument(
        "--sheet",
        type=Path,
        help="Local wide cell sheet (CSV export) to convert",
    )
    parser.add_argument(
        "--workbook",
        default=WORKBOOK_ID,
        help="Google Sheets workbook id for --tab (default: the lab workbook)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Long manifest to write (default: scripts/recordings_<tab>.csv "
             "for --tab, scripts/recordings.csv for --sheet)",
    )
    parser.add_argument(
        "--check-files",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Report manifest rows whose ABF is not on disk (default: on)",
    )
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = REPO_ROOT / "scripts" / f"{default_stem(args.tab)}.csv"

    sheet = load_sheet(args)
    profile = TAB_PROFILES.get(args.tab or "")
    if profile:
        print(f"Using the {args.tab!r} tab profile: {sorted(profile['columns'])}")
        long_df, unresolved = wide_to_long(
            sheet, profile["columns"], profile.get("drug")
        )
    else:
        long_df, unresolved = wide_to_long(sheet)

    if unresolved:
        print(f"\n=== {len(unresolved)} entry(ies) could not be resolved to a filename ===")
        for cell_id, column, reason in unresolved:
            print(f"  {cell_id}  {column}: {reason}")

    if long_df.empty:
        raise SystemExit("Conversion produced no rows -- is this the right sheet?")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(args.out, index=False, quoting=csv.QUOTE_MINIMAL)

    n_cells = long_df["cell_id"].nunique()
    n_blocks = long_df.groupby(["cell_id", "seq"]).ngroups
    print(f"Wrote {args.out}")
    print(f"  {len(long_df)} recordings  |  {n_cells} cells  |  {n_blocks} blocks")
    print("\n  by condition / protocol:")
    for (condition, protocol), n in long_df.groupby(["condition", "protocol"]).size().items():
        print(f"    {condition:>10}  {protocol:<12} {n}")

    if args.check_files:
        missing = missing_files(long_df)
        if missing:
            print(f"\n=== {len(missing)} file(s) not found ===")
            for cell_id, path in missing:
                print(f"  {cell_id}  {path}")
        else:
            print(f"\n  all {len(long_df)} file(s) found on disk")

    counts = long_df.groupby(["cell_id", "seq", "protocol"]).size()
    dupes = counts[counts > 1]
    if not dupes.empty:
        print(
            f"\n  {len(dupes)} block(s) with a repeated protocol (expanded "
            "multi-file cells; batch validation will report these):"
        )
        for (cell_id, seq, protocol), n in dupes.items():
            print(f"    {cell_id}  seq={seq}  {protocol} x{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
