#!/usr/bin/env python3
"""Check prostate VMAT dose constraints against a Monaco cumulative DVH export.

The text export has a metadata line, a column header, then rows of
``Structure  Dose(Gy)  Volume(%)``. Volume is the percent of the structure
receiving at least that dose, so it falls as dose rises.

D-type metrics (for example D96%) are read by linear interpolation of dose
between the two consecutive rows whose volume brackets the target percent.
V-type metrics (for example V75Gy) are the volume at the requested dose:
the exact row when that dose is present, otherwise linear interpolation
between the nearest dose below and the nearest dose above.

Mean dose is the trapezoidal integral of the cumulative curve,
``Dmean = (1/100) * sum((D_i + D_{i+1})/2 * (V_i - V_{i+1}))``.
The homogeneity index is ``HI = (D2% - D98%) / D50%``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


DEFAULT_DVH = Path(r"C:\Users\Jonathan\Desktop\Research\WKF0003_TestVMATJoV1_DVH_1.txt")

# (metric label, volume percent, must be strictly greater than this dose in Gy)
PTV_D_CONSTRAINTS = (("D96%", 96.0, 76.0),)

# (metric label, dose in Gy, volume percent must be strictly less than this)
RECTUM_V_CONSTRAINTS = (
    ("V75Gy", 75.0, 10.0),
    ("V65Gy", 65.0, 17.0),
    ("V40Gy", 40.0, 35.0),
)
BLADDER_V_CONSTRAINTS = (
    ("V65Gy", 65.0, 25.0),
    ("V40Gy", 40.0, 50.0),
)
FEMORAL_HEAD_V_CONSTRAINTS = (("V50Gy", 50.0, 5.0),)

DMAX_LIMIT_GY = 83.6

_FEMORAL_HEAD = re.compile(r"femoral|femur|(^|[^a-z])fh([^a-z]|$)", re.IGNORECASE)
# External contour and immobilization hardware are not organs at risk.
_NOT_OAR = re.compile(
    r"patient|external|body|skin|carbon fiber|foam core|couch|table|bolus",
    re.IGNORECASE,
)


def parse_dvh(path: Path) -> dict[str, list[tuple[float, float]]]:
    """Return structure name -> [(dose Gy, volume %)] sorted by increasing dose."""
    structures: dict[str, list[tuple[float, float]]] = {}
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                dose = float(parts[-2])
                volume = float(parts[-1])
            except ValueError:
                continue
            name = " ".join(parts[:-2])
            structures.setdefault(name, []).append((dose, volume))

    for points in structures.values():
        points.sort(key=lambda point: point[0])
    return structures


def _exact_names(structures: dict[str, list[tuple[float, float]]], *names: str) -> list[str]:
    wanted = {name.casefold() for name in names}
    return [name for name in structures if name.casefold() in wanted]


def match_ptv(structures: dict[str, list[tuple[float, float]]]) -> list[str]:
    exact = _exact_names(structures, "PTV")
    if exact:
        return exact
    return [name for name in structures if name.casefold().startswith("ptv")]


def match_rectum(structures: dict[str, list[tuple[float, float]]]) -> list[str]:
    exact = _exact_names(structures, "rectum", "rectum ")
    if exact:
        return exact
    return [name for name in structures if "rectum" in name.casefold()]


def match_bladder(structures: dict[str, list[tuple[float, float]]]) -> list[str]:
    exact = _exact_names(structures, "bladder")
    if exact:
        return exact
    return [name for name in structures if "bladder" in name.casefold()]


def match_femoral_heads(structures: dict[str, list[tuple[float, float]]]) -> list[str]:
    return [name for name in structures if _FEMORAL_HEAD.search(name)]


def dose_at_volume(
    points: list[tuple[float, float]], target_volume: float
) -> tuple[float | None, str | None]:
    """Dose (Gy) where the cumulative volume equals ``target_volume``.

    Uses the downward crossing (volume falls through the target). On a flat
    stretch sitting exactly on the target, the dose at the high-dose end of
    that stretch is returned.
    """
    if not points:
        return None, "no DVH points"

    chosen: tuple[float, float, float, float] | None = None
    for (d1, v1), (d2, v2) in zip(points, points[1:]):
        if v1 >= target_volume >= v2:
            chosen = (d1, v1, d2, v2)
            if v2 < target_volume:
                break

    if chosen is None:
        # A single point, or the curve never reaches the target.
        for dose, volume in points:
            if abs(volume - target_volume) <= 1e-6:
                return dose, None
        volumes = [volume for _, volume in points]
        low, high = min(volumes), max(volumes)
        return None, (
            f"volume {target_volume:g}% is outside the DVH range "
            f"({low:.3f}–{high:.3f}%)"
        )

    d1, v1, d2, v2 = chosen
    if abs(v2 - v1) < 1e-12:
        return d2, None
    fraction = (target_volume - v1) / (v2 - v1)
    return d1 + fraction * (d2 - d1), None


def volume_at_dose(
    points: list[tuple[float, float]], target_dose: float
) -> tuple[float | None, str | None]:
    """Volume (%) receiving at least ``target_dose`` Gy.

    Exact dose rows are used as-is. Otherwise the volume is interpolated
    between the nearest lower and nearest higher dose. Doses outside the
    sampled curve are not extrapolated: below the curve the volume at the
    first point is used, and above the curve the volume is 0% only when the
    curve has already fallen to 0%.
    """
    if not points:
        return None, "no DVH points"

    exact = [volume for dose, volume in points if abs(dose - target_dose) <= 1e-6]
    if exact:
        return exact[0], None

    if target_dose < points[0][0]:
        return points[0][1], "dose is below the DVH range; using the volume at the lowest dose"

    if target_dose > points[-1][0]:
        if points[-1][1] <= 1e-9:
            return 0.0, "dose is above the DVH range; volume is 0%"
        return None, (
            f"dose {target_dose:g} Gy is above the DVH maximum "
            f"({points[-1][0]:.3f} Gy) and the curve does not reach 0%"
        )

    lower: tuple[float, float] | None = None
    upper: tuple[float, float] | None = None
    for dose, volume in points:
        if dose <= target_dose:
            lower = (dose, volume)
        if dose >= target_dose and upper is None:
            upper = (dose, volume)
            break

    if lower is None or upper is None:
        return None, f"dose {target_dose:g} Gy is not bracketed by the DVH"

    d1, v1 = lower
    d2, v2 = upper
    if abs(d2 - d1) < 1e-12:
        return v1, None
    fraction = (target_dose - d1) / (d2 - d1)
    return v1 + fraction * (v2 - v1), None


def mean_dose(
    points: list[tuple[float, float]],
) -> tuple[float | None, str | None]:
    """Mean dose (Gy) from a cumulative DVH, volume in percent.

    ``Dmean = (1/100) * Σ (D_i + D_{i+1})/2 * (V_i - V_{i+1})``
    over consecutive rows in increasing-dose order.
    """
    if len(points) < 2:
        return None, "need at least two DVH points to integrate the mean dose"

    total = 0.0
    covered = 0.0
    for (dose_1, volume_1), (dose_2, volume_2) in zip(points, points[1:]):
        delta_volume = volume_1 - volume_2
        total += (dose_1 + dose_2) / 2.0 * delta_volume
        covered += delta_volume

    note = None
    if abs(covered - 100.0) > 0.5:
        note = f"DVH volume span is {covered:.3f}%, not 100%"
    return total / 100.0, note


def homogeneity_index(
    points: list[tuple[float, float]],
) -> tuple[float | None, str | None]:
    """HI = (D2% - D98%) / D50%, with each dose linearly interpolated."""
    if not points:
        return None, "no DVH points"

    doses: dict[str, float] = {}
    for label, volume in (("D2%", 2.0), ("D98%", 98.0), ("D50%", 50.0)):
        dose, note = dose_at_volume(points, volume)
        if dose is None:
            return None, note or f"{label} is outside the DVH range"
        doses[label] = dose

    if abs(doses["D50%"]) < 1e-12:
        return None, "D50% is 0 Gy, so HI is undefined"
    hi = (doses["D2%"] - doses["D98%"]) / doses["D50%"]
    return hi, None


def global_dmax(
    structures: dict[str, list[tuple[float, float]]],
) -> tuple[float | None, str | None]:
    """Highest dose that still covers a nonzero volume, and which structure.

    Monaco appends the plan-maximum dose at 0% volume onto every structure.
    Those empty bins are ignored so an unirradiated organ is not given the
    plan maximum.
    """
    best_dose: float | None = None
    best_name: str | None = None
    for name, points in structures.items():
        for dose, volume in points:
            if volume > 0 and (best_dose is None or dose > best_dose):
                best_dose = dose
                best_name = name
    return best_dose, best_name


def _result(
    structure: str,
    metric: str,
    actual: str,
    criterion: str,
    status: str,
    note: str | None = None,
) -> dict[str, str]:
    row = {
        "Structure": structure,
        "Metric": metric,
        "Actual Value": actual,
        "Criterion": criterion,
        "Pass/Fail": status,
    }
    if note:
        row["note"] = note
    return row


def _dose_row(
    structure: str,
    metric: str,
    points: list[tuple[float, float]] | None,
    target_volume: float,
    limit_gy: float,
) -> dict[str, str]:
    criterion = f"> {limit_gy:g} Gy"
    if points is None:
        return _result(structure, metric, "—", criterion, "N/A", "structure not found")
    dose, note = dose_at_volume(points, target_volume)
    if dose is None:
        return _result(structure, metric, "out of range", criterion, "N/A", note)
    status = "Pass" if dose > limit_gy else "Fail"
    return _result(structure, metric, f"{dose:.3f} Gy", criterion, status, note)


def _volume_row(
    structure: str,
    metric: str,
    points: list[tuple[float, float]] | None,
    target_dose: float,
    limit_percent: float,
) -> dict[str, str]:
    criterion = f"< {limit_percent:g}%"
    if points is None:
        return _result(structure, metric, "—", criterion, "N/A", "structure not found")
    volume, note = volume_at_dose(points, target_dose)
    if volume is None:
        return _result(structure, metric, "out of range", criterion, "N/A", note)
    status = "Pass" if volume < limit_percent else "Fail"
    return _result(structure, metric, f"{volume:.3f}%", criterion, status, note)


def _mean_row(
    structure: str, points: list[tuple[float, float]] | None
) -> dict[str, str]:
    if points is None:
        return _result(structure, "Dmean", "—", "—", "N/A", "structure not found")
    value, note = mean_dose(points)
    if value is None:
        return _result(structure, "Dmean", "—", "—", "N/A", note)
    return _result(structure, "Dmean", f"{value:.3f} Gy", "—", "—", note)


def _hi_row(
    structure: str, points: list[tuple[float, float]] | None
) -> dict[str, str]:
    if points is None:
        return _result(structure, "HI", "—", "—", "N/A", "structure not found")
    value, note = homogeneity_index(points)
    if value is None:
        return _result(structure, "HI", "undefined", "—", "N/A", note)
    return _result(structure, "HI", f"{value:.3f}", "—", "—", note)


def _volume_metric_row(
    structure: str,
    metric: str,
    points: list[tuple[float, float]] | None,
    target_dose: float,
) -> dict[str, str]:
    if points is None:
        return _result(structure, metric, "—", "—", "N/A", "structure not found")
    volume, note = volume_at_dose(points, target_dose)
    if volume is None:
        return _result(structure, metric, "out of range", "—", "N/A", note)
    return _result(structure, metric, f"{volume:.3f}%", "—", "—", note)

def _rows_for(
    structures: dict[str, list[tuple[float, float]]],
    names: list[str],
    missing_label: str,
    constraints: tuple[tuple[str, float, float], ...],
) -> list[dict[str, str]]:
    if not names:
        return [
            *[
                _volume_row(missing_label, metric, None, dose, limit)
                for metric, dose, limit in constraints
            ],
            _mean_row(missing_label, None),
            _hi_row(missing_label, None),
        ]
    rows: list[dict[str, str]] = []
    for name in names:
        for metric, dose, limit in constraints:
            rows.append(_volume_row(name, metric, structures[name], dose, limit))
        rows.append(_mean_row(name, structures[name]))
        rows.append(_hi_row(name, structures[name]))
    return rows


def evaluate(structures: dict[str, list[tuple[float, float]]]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []

    ptv_names = match_ptv(structures)
    rectum_names = match_rectum(structures)
    bladder_names = match_bladder(structures)
    femoral_names = match_femoral_heads(structures)

    if not ptv_names:
        for metric, volume, limit in PTV_D_CONSTRAINTS:
            rows.append(_dose_row("PTV", metric, None, volume, limit))
        rows.append(_volume_metric_row("PTV", "V76Gy", None, 76.0))
        rows.append(_hi_row("PTV", None))
    else:
        for name in ptv_names:
            for metric, volume, limit in PTV_D_CONSTRAINTS:
                rows.append(_dose_row(name, metric, structures[name], volume, limit))
            rows.append(_volume_metric_row(name, "V76Gy", structures[name], 76.0))
            rows.append(_hi_row(name, structures[name]))

    rows.extend(_rows_for(structures, rectum_names, "Rectum", RECTUM_V_CONSTRAINTS))
    rows.extend(_rows_for(structures, bladder_names, "Bladder", BLADDER_V_CONSTRAINTS))
    rows.extend(
        _rows_for(structures, femoral_names, "Femoral head", FEMORAL_HEAD_V_CONSTRAINTS)
    )

    already = set(ptv_names + rectum_names + bladder_names + femoral_names)
    for name in structures:
        if name in already or _NOT_OAR.search(name):
            continue
        rows.append(_mean_row(name, structures[name]))
        rows.append(_hi_row(name, structures[name]))

    dmax, source = global_dmax(structures)
    criterion = f"< {DMAX_LIMIT_GY:g} Gy"
    if dmax is None:
        rows.append(_result("Patient", "Dmax", "—", criterion, "N/A", "no DVH points"))
    else:
        status = "Pass" if dmax < DMAX_LIMIT_GY else "Fail"
        note = f"highest dose with volume > 0, on {source}"
        rows.append(_result("Patient", "Dmax", f"{dmax:.3f} Gy", criterion, status, note))
    return rows


def format_table(rows: list[dict[str, str]]) -> str:
    columns = ("Structure", "Metric", "Actual Value", "Criterion", "Pass/Fail")
    widths = [
        max(len(column), *(len(row[column]) for row in rows)) for column in columns
    ]
    header = "  ".join(column.ljust(width) for column, width in zip(columns, widths))
    rule = "  ".join("-" * width for width in widths)
    body = [
        "  ".join(row[column].ljust(width) for column, width in zip(columns, widths))
        for row in rows
    ]
    return "\n".join([header, rule, *body])


def print_report(path: Path, rows: list[dict[str, str]]) -> None:
    print(f"DVH file: {path}")
    print()
    print(format_table(rows))
    print()

    notes = [f"{row['Structure']} {row['Metric']}: {row['note']}" for row in rows if row.get("note")]
    if notes:
        print("Notes:")
        for note in notes:
            print(f"  - {note}")
        print()

    passed = sum(row["Pass/Fail"] == "Pass" for row in rows)
    failed = sum(row["Pass/Fail"] == "Fail" for row in rows)
    skipped = sum(row["Pass/Fail"] == "N/A" for row in rows)
    described = sum(row["Pass/Fail"] == "—" for row in rows)
    print(f"Summary: {passed} passed, {failed} failed, {skipped} not evaluated")
    print(f"         {passed + failed + skipped} constraints in total")
    if described:
        print(f"         {described} metrics reported without a criterion (Dmean, HI)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check Monaco DVH dose constraints for a prostate VMAT plan."
    )
    parser.add_argument(
        "dvh",
        nargs="?",
        type=Path,
        default=DEFAULT_DVH,
        help=f"Monaco DVH text file (default: {DEFAULT_DVH})",
    )
    args = parser.parse_args(argv)

    if not args.dvh.is_file():
        print(f"DVH file not found: {args.dvh}", file=sys.stderr)
        return 1

    structures = parse_dvh(args.dvh)
    if not structures:
        print(f"No structure rows found in {args.dvh}", file=sys.stderr)
        return 1

    print_report(args.dvh, evaluate(structures))
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ===== Streamlit 網頁介面 =====
import streamlit as st
import tempfile

st.title("Monaco DVH 轉換器")
st.write("上傳 Monaco DVH statistics 文字檔，結果表格可直接選取複製到 Excel。")

uploaded = st.file_uploader("選擇 DVH 文字檔", type=["txt", "csv"])

if uploaded is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)

    structures = parse_dvh(tmp_path)
    if not structures:
        st.error("找不到任何結構資料，請確認這是 Monaco 匯出的 DVH 文字檔。")
    else:
        rows = evaluate(structures)
        columns = ("Structure", "Metric", "Actual Value", "Criterion", "Pass/Fail")
        html = "<table border='1' cellspacing='0' cellpadding='4'>"
        html += "<tr>" + "".join(f"<th>{c}</th>" for c in columns) + "</tr>"
        for row in rows:
            html += "<tr>" + "".join(f"<td>{row[c]}</td>" for c in columns) + "</tr>"
        html += "</table>"
        st.markdown(html, unsafe_allow_html=True)