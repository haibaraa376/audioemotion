"""从真实验证日志和评测汇总生成报告图表。"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / "outputs"
PALETTE = ("#2C5985", "#BD683A", "#43815F", "#834C8C", "#008692", "#675B4B")
NAMES = {
    "base_cnn": "BaseCNN",
    "tf_msnet": "TFMSNet",
    "tf_anet": "TFANet",
    "tf_msanet": "TFMSANet",
    "lite_msanet": "LiteMSANet",
    "wav2vec2": "Wav2Vec2",
}
MARKERS = ("o", "s", "^", "D", "P", "X")


def save(fig, name):
    path = OUTPUT / "figures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(path)


def training_curves(models):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for name, color in zip(models, PALETTE):
        with (OUTPUT / "logs" / name / "history.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) for row in rows]
        for ax, key in zip(axes, ("val_macro_f1", "val_loss")):
            ax.plot(epochs, [float(row[key]) for row in rows], label=NAMES[name], color=color, lw=1.8)
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set(title="Validation macro-F1", ylabel="Macro-F1")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(title="Validation loss", ylabel="Cross-entropy loss")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "training_curves")


def noise_robustness(models, noise):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    for (name, results), color, marker in zip(models.items(), PALETTE, MARKERS):
        tests = results["test"]
        if noise not in tests:
            continue
        snrs = sorted(tests[noise].values(), key=lambda row: row["snr_db"], reverse=True)
        x = list(range(1 + len(snrs)))
        for ax, metric in zip(axes, ("accuracy", "macro_f1")):
            ax.plot(x, [tests["clean"][metric], *[row[metric] for row in snrs]],
                    label=NAMES[name], color=color, marker=marker, ms=5, lw=1.7)
            ax.set_xticks(x, ["Clean", *[f"{row['snr_db']:g}" for row in snrs]])
            ax.set_xlabel("SNR (dB)")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set(title="Accuracy", ylabel="Test score")
    axes[1].set(title="Macro-F1")
    fig.suptitle("Gaussian white noise" if noise == "gaussian" else "ESC-50 background noise")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, f"noise_robustness_{noise}")


def confusion_plot(result, labels):
    matrix = np.array(result["test"]["clean"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.3, 5.1), layout="constrained")
    heatmap = ax.imshow(matrix, cmap="Blues", vmin=0)
    for (row, col), value in np.ndenumerate(matrix):
        ax.text(col, row, f"{value}", ha="center", va="center",
                color="white" if value > matrix.max() * 0.55 else "#182B41")
    ax.set(
        xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels,
        xlabel="Predicted emotion", ylabel="True emotion", title="TFMSANet on clean speech",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    fig.colorbar(heatmap, ax=ax, label="Utterances", shrink=0.85)
    save(fig, "confusion_matrix_tf_msanet")


def efficiency_plot(models):
    if not any(result["efficiency"] for result in models.values()):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained", sharey=True)
    has_gpu = all(
        result["efficiency"]["gpu_ms"] is not None for result in models.values() if result["efficiency"]
    )
    latency = "gpu_ms" if has_gpu else "cpu_ms"
    for (name, result), color, marker in zip(models.items(), PALETTE, MARKERS):
        profile = result["efficiency"]
        if profile is None:
            continue
        for ax, key in zip(axes, ("params", latency)):
            ax.scatter(profile[key], result["test"]["clean"]["accuracy"], label=NAMES[name],
                       color=color, s=60, marker=marker, zorder=3)
            ax.set_xscale("log")
    axes[0].set(xlabel="Parameters (log scale)", ylabel="Clean test accuracy")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlabel(f"{'GPU' if has_gpu else 'CPU'} inference latency (ms, log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(fig, "efficiency_tradeoff")


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#E0E5E9", "grid.linewidth": 0.6,
    })
    summary = json.loads((OUTPUT / "metrics" / "summary.json").read_text(encoding="utf-8"))
    models = summary["models"]
    training_curves(models)
    for noise in ("gaussian", "esc50"):
        if any(noise in result["test"] for result in models.values()):
            noise_robustness(models, noise)
    if "tf_msanet" in models:
        confusion_plot(models["tf_msanet"], summary["labels"])
    efficiency_plot(models)


if __name__ == "__main__":
    main()
