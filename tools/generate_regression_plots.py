from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mira220.comparison import (
    block_regression_values,
    load_mira_output,
    load_rgn_tiff,
    regression_metrics,
    align_pair,
)
from mira220.correction import load_yaml


matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


SESSIONS = ("2026-06-04", "2026-06-05", "2026-06-06")
BASE = Path(r"C:\Users\jayal\droid-data\sessions")
TARGET = load_yaml(Path("config/targets/aruco830_flat_patches.yaml"))
MAX_PLOT_POINTS = 100_000


def sample(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if x.size <= MAX_PLOT_POINTS:
        return x, y
    idx = np.linspace(0, x.size - 1, MAX_PLOT_POINTS, dtype=np.int64)
    return x[idx], y[idx]


def plot_regression(path: Path, gold: np.ndarray, mira: np.ndarray, title: str) -> dict:
    metrics = regression_metrics(gold, mira)
    plot_gold, plot_mira = sample(gold, mira)
    limits = [
        float(min(plot_gold.min(), plot_mira.min())),
        float(max(plot_gold.max(), plot_mira.max())),
    ]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.hexbin(plot_gold, plot_mira, gridsize=80, mincnt=1, cmap="viridis")
    ax.plot(limits, limits, "k--", linewidth=1.0, label="1:1")
    ax.plot(
        limits,
        np.asarray(limits) * metrics["slope"] + metrics["intercept"],
        "r-",
        linewidth=1.2,
        label="Fit",
    )
    ax.set(
        title=f"{title}\nr={metrics['pearson_correlation']:.4f}  R2={metrics['r_squared']:.4f}  RMSE={metrics['rmse']:.4f}",
        xlabel="MAPIR NDVI (16x16 block mean)",
        ylabel="Mira220 NDVI (16x16 block mean)",
        xlim=limits,
        ylim=limits,
    )
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return metrics


def pair_values(pair: dict) -> tuple[np.ndarray, np.ndarray]:
    mira_ndvi, mira_rgn = load_mira_output(Path(pair["mira_output"]))
    gold_rgn = load_rgn_tiff(Path(pair["gold_tiff"]))
    aligned = align_pair(
        mira_ndvi,
        mira_rgn,
        gold_rgn,
        int(TARGET["marker_id"]),
        TARGET["dictionary"],
    )
    return block_regression_values(
        aligned["gold_ndvi"],
        aligned["aligned_mira_ndvi"],
        aligned["valid_mask"],
    )


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def main() -> None:
    manifest = []
    for session_id in SESSIONS:
        session_dir = BASE / session_id
        results_dir = session_dir / "results"
        summary_path = results_dir / "session_validation_summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        plot_root = results_dir / "regression_plots"
        for variant in data["variant_ranking"]:
            variant_name = variant["variant"]
            pairs = variant.get("best_pairs", [])
            all_gold = []
            all_mira = []
            for index, pair in enumerate(pairs, start=1):
                gold, mira = pair_values(pair)
                all_gold.append(gold)
                all_mira.append(mira)
                mira_id = Path(pair["mira_output"]).name
                gold_id = Path(pair["gold_tiff"]).stem
                out = plot_root / variant_name / f"{index:02d}_{safe_name(mira_id)}__{safe_name(gold_id)}.png"
                metrics = plot_regression(out, gold, mira, f"{session_id} {variant_name}\n{mira_id} vs {gold_id}")
                manifest.append(
                    {
                        "session": session_id,
                        "variant": variant_name,
                        "kind": "pair",
                        "plot": str(out),
                        "mira_output": pair["mira_output"],
                        "gold_tiff": pair["gold_tiff"],
                        "pearson_r": metrics["pearson_correlation"],
                        "r_squared": metrics["r_squared"],
                        "rmse": metrics["rmse"],
                        "mae": metrics["mae"],
                        "mean_bias": metrics["mean_bias"],
                        "block_count": int(gold.size),
                    }
                )
            if all_gold:
                combined_gold = np.concatenate(all_gold)
                combined_mira = np.concatenate(all_mira)
                out = plot_root / variant_name / "_combined_best_pairs.png"
                metrics = plot_regression(out, combined_gold, combined_mira, f"{session_id} {variant_name}\ncombined best pairs")
                manifest.append(
                    {
                        "session": session_id,
                        "variant": variant_name,
                        "kind": "combined",
                        "plot": str(out),
                        "pearson_r": metrics["pearson_correlation"],
                        "r_squared": metrics["r_squared"],
                        "rmse": metrics["rmse"],
                        "mae": metrics["mae"],
                        "mean_bias": metrics["mean_bias"],
                        "block_count": int(combined_gold.size),
                    }
                )
        (plot_root / "regression_plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (BASE / "regression_plot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(BASE / "regression_plot_manifest.json")


if __name__ == "__main__":
    main()
