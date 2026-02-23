"""Utility to plot FORA reconstruction metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np


def _load_metrics(path: Path) -> Dict[str, Dict[str, float]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    required = ("known_metrics", "hidden_metrics")
    for key in required:
        if key not in payload:
            raise KeyError(f"Missing '{key}' in {path}")
    return {"known": payload["known_metrics"], "hidden": payload["hidden_metrics"]}


def _plot(metrics: Dict[str, Dict[str, float]], output: Path, title: str) -> None:
    labels = ["PSNR", "SSIM"]
    known_values = [metrics["known"].get("psnr", 0.0), metrics["known"].get("ssim", 0.0)]
    hidden_values = [metrics["hidden"].get("psnr", 0.0), metrics["hidden"].get("ssim", 0.0)]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - width / 2, known_values, width, label="Architecture Known", color="#4C72B0")
    ax.bar(x + width / 2, hidden_values, width, label="Architecture Hidden", color="#DD8452")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.legend()
    for idx, value in enumerate(known_values):
        ax.text(x[idx] - width / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    for idx, value in enumerate(hidden_values):
        ax.text(x[idx] + width / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot FORA metrics from summary.json")
    parser.add_argument("--summary", type=Path, required=True, help="Path to fora_summary.json")
    parser.add_argument("--output", type=Path, required=True, help="Where to save the PNG figure")
    parser.add_argument("--title", type=str, default="FORA Reconstruction Metrics")
    args = parser.parse_args()

    metrics = _load_metrics(args.summary)
    _plot(metrics, args.output, args.title)


if __name__ == "__main__":
    main()
