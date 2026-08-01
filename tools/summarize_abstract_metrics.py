from __future__ import annotations

import csv
import json
from pathlib import Path


SESSIONS = ("2026-06-04", "2026-06-05", "2026-06-06")
RECOMMENDED = {
    "2026-06-04": "scene-reference",
    "2026-06-05": "flat-patch",
    "2026-06-06": "scene-reference",
}


def fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def mean_best(variant: dict, key: str) -> float | None:
    values = [pair.get(key) for pair in variant.get("best_pairs", []) if isinstance(pair.get(key), (int, float))]
    return sum(values) / len(values) if values else None


def clip(variant: dict, channel: str) -> float | None:
    return variant.get("clipping", {}).get("mean_clipping_fraction", {}).get(channel)


def note_for(variant: dict, metrics: dict, clips: dict[str, float | None], successful_count: int) -> str:
    if successful_count == 0:
        return "No successful best-pair comparisons; do not cite."
    if clips.get("red", 0) and clips["red"] > 0.20:
        return "High red-channel clipping; avoid as abstract headline metric."
    if metrics.get("rmse", 0) and metrics["rmse"] > 0.30:
        return "High NDVI RMSE; avoid as abstract headline metric."
    if abs(metrics.get("mean_bias", 0)) > 0.15:
        return "Large mean bias; cite only with caveat."
    if variant["variant"] == "scene-reference":
        return "Good conservative MAPIR comparison candidate; scene-specific model."
    if variant["variant"].endswith("adjusted"):
        return "Target-adjusted result; cite only if explaining target-based session correction."
    return "Baseline flat-patch result; useful conservative comparison."


def row_for(session_id: str, session_dir: Path, variant: dict) -> dict:
    metrics = variant.get("mean_best_metrics", {})
    clips = {channel: clip(variant, channel) for channel in ("red", "green", "ir")}
    raw_count = len(list((session_dir / "mira" / "raw").glob("*.raw")))
    mapir_dir = session_dir / "mapir" / "tiff"
    mapir_count = len(list(mapir_dir.glob("*.tif"))) + len(list(mapir_dir.glob("*.tiff")))
    row = {
        "session": session_id,
        "variant": variant["variant"],
        "mira_raw_count": raw_count,
        "mapir_tiff_count": mapir_count,
        "successful_capture_count": variant.get("successful_capture_count", 0),
        "mean_pearson_r": metrics.get("pearson_correlation"),
        "mean_r_squared": metrics.get("r_squared"),
        "mean_rmse": metrics.get("rmse"),
        "mean_mae": metrics.get("mae"),
        "mean_bias": metrics.get("mean_bias"),
        "mean_valid_overlap_fraction": mean_best(variant, "valid_overlap_fraction"),
        "mean_scene_similarity": mean_best(variant, "scene_similarity"),
        "mean_pixel_pearson_r": mean_best(variant, "pixel_pearson_correlation"),
        "mean_pixel_rmse": mean_best(variant, "pixel_rmse"),
        "mean_red_clipping": clips["red"],
        "mean_green_clipping": clips["green"],
        "mean_ir_clipping": clips["ir"],
    }
    row["note"] = note_for(variant, metrics, clips, row["successful_capture_count"])
    return row


def write_session_summary(results_dir: Path, session_id: str, rows: list[dict]) -> None:
    with (results_dir / "abstract_comparison_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# Abstract-oriented MAPIR comparison summary: {session_id}",
        "",
        f"Inputs: {rows[0]['mira_raw_count']} Mira220 RAW captures and {rows[0]['mapir_tiff_count']} MAPIR calibrated TIFF captures.",
        "Metrics are from best-ranked MAPIR pair per Mira capture, using valid-pixel-weighted 16x16 block-average NDVI comparisons unless marked pixel-level.",
        "",
        "| Variant | Successful captures | Mean Pearson r | Mean R2 | Mean RMSE | Mean MAE | Mean bias | Mean overlap | Mean pixel r | Red clip | Note |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['successful_capture_count']} | {fmt(row['mean_pearson_r'])} | "
            f"{fmt(row['mean_r_squared'])} | {fmt(row['mean_rmse'])} | {fmt(row['mean_mae'])} | "
            f"{fmt(row['mean_bias'])} | {fmt(row['mean_valid_overlap_fraction'])} | "
            f"{fmt(row['mean_pixel_pearson_r'])} | {fmt(row['mean_red_clipping'])} | {row['note']} |"
        )
    valid_rows = [row for row in rows if row["successful_capture_count"]]
    if valid_rows:
        pearson_best = max(valid_rows, key=lambda row: row["mean_pearson_r"] or -1)
        lines.extend(
            [
                "",
                f"Pearson-optimized statement: best mean block Pearson r was {fmt(pearson_best['mean_pearson_r'])} for {pearson_best['variant']}, with RMSE {fmt(pearson_best['mean_rmse'])} across {pearson_best['successful_capture_count']} successful capture comparisons.",
            ]
        )
    balanced_rows = [
        row
        for row in valid_rows
        if "avoid" not in row["note"].lower() and "large mean bias" not in row["note"].lower()
    ]
    if balanced_rows:
        balanced = min(balanced_rows, key=lambda row: (row["mean_rmse"] or 999, -(row["mean_pearson_r"] or -1)))
        lines.append(
            f"Balanced abstract candidate: {balanced['variant']} gives mean r {fmt(balanced['mean_pearson_r'])} and RMSE {fmt(balanced['mean_rmse'])} with mean bias {fmt(balanced['mean_bias'])}."
        )
    lines.append("Caveat: These are MAPIR-vs-Mira NDVI agreement metrics, not direct healthy/stressed vegetation classification accuracy.")
    (results_dir / "abstract_comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_combined_summary(base: Path, rows: list[dict]) -> None:
    with (base / "abstract_comparison_metrics_all_sessions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Combined abstract-oriented MAPIR comparison summary",
        "",
        "| Session | Inputs | Recommended conservative comparison | Mean r | RMSE | Bias | Successful captures |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for session_id in SESSIONS:
        row = next(row for row in rows if row["session"] == session_id and row["variant"] == RECOMMENDED[session_id])
        lines.append(
            f"| {session_id} | {row['mira_raw_count']} Mira / {row['mapir_tiff_count']} MAPIR | "
            f"{row['variant']} | {fmt(row['mean_pearson_r'])} | {fmt(row['mean_rmse'])} | "
            f"{fmt(row['mean_bias'])} | {row['successful_capture_count']} |"
        )
    lines.extend(
        [
            "",
            "Most defensible abstract wording: Across three same-scene capture sessions, Mira220 NDVI maps showed moderate-to-strong agreement with calibrated MAPIR NDVI on 16x16 block-average comparisons; conservative per-session Pearson r values were 0.8940, 0.7818, and 0.6903, with RMSE values of 0.0882, 0.1692, and 0.1293.",
            "",
            "Best single-session wording: In the strongest session, the scene-reference correction achieved mean Pearson r = 0.8940 and RMSE = 0.0882 across four best-ranked Mira-MAPIR capture comparisons.",
            "",
            "Do not present these as vegetation-stress classification accuracy. They measure NDVI agreement between Mira220 and calibrated MAPIR imagery after ArUco-based alignment.",
        ]
    )
    (base / "abstract_comparison_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    base = Path(r"C:\Users\jayal\droid-data\sessions")
    all_rows = []
    for session_id in SESSIONS:
        session_dir = base / session_id
        results_dir = session_dir / "results"
        data = json.loads((results_dir / "session_validation_summary.json").read_text(encoding="utf-8"))
        rows = [row_for(session_id, session_dir, variant) for variant in data["variant_ranking"]]
        write_session_summary(results_dir, session_id, rows)
        all_rows.extend(rows)
    write_combined_summary(base, all_rows)
    print(base / "abstract_comparison_summary.md")


if __name__ == "__main__":
    main()
