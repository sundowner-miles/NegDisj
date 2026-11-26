"""Aggregate per-span head x layer attention differences (B - A) and plot heatmaps.

Reads outputs/span_head/{model}/{sample_id}.npz written by
extract_span_head_attention.py and produces, per model, a 2x4 figure:
  top row    : outgoing pattern change of the span (total variation distance
               between the B and A attention-row bucket distributions)
  bottom row : signed B - A difference of attention received from the final
               position
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from formal_run import ROOT, load_samples

FONT = "/root/.cache/fonts/NotoSansSC-Regular.otf"
if Path(FONT).is_file():
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

SPAN_LABELS = {
    "rule_left_negation": "规则左侧否定号",
    "rule_left_individual": "规则左个体",
    "fact_predicate": "事实谓词",
    "final": "最终预测位",
}
MODEL_LABELS = {"qwen35-4b": "Qwen3.5-4B", "qwen35-9b": "Qwen3.5-9B"}


def load_pairs(model_id: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str], int]:
    base = ROOT / "outputs" / "span_head" / model_id
    families = sorted({row["family_id"] for row in load_samples(None)})
    tv_rows: list[np.ndarray] = []
    in_rows: list[np.ndarray] = []
    layers: list[str] | None = None
    spans: list[str] | None = None
    used = 0
    for family in families:
        fa, fb = base / f"{family}-A.npz", base / f"{family}-B.npz"
        if not (fa.is_file() and fb.is_file()):
            continue
        za, zb = np.load(fa), np.load(fb)
        out_a, out_b = za["out_mass"], zb["out_mass"]  # [L, H, S, B]
        tv = 0.5 * np.abs(out_b - out_a).sum(axis=-1)  # [L, H, S]
        tv_rows.append(tv)
        in_rows.append(zb["in_final"] - za["in_final"])  # [L, H, S]
        layers = [f"L{int(x)}" for x in za["layers"]]
        spans = [str(s) for s in za["target_spans"]]
        used += 1
    if not tv_rows:
        raise SystemExit(f"no span_head npz pairs found for {model_id}; run extract_span_head_attention.py first")
    return np.mean(tv_rows, axis=0), np.mean(in_rows, axis=0), layers or [], spans or [], used


def plot_model(model_id: str) -> Path:
    tv, din, layers, spans, used = load_pairs(model_id)
    n_layers, n_heads, n_spans = tv.shape
    fig, axes = plt.subplots(
        2, n_spans, figsize=(3.4 * n_spans, 7.6), sharex=True, sharey=True, layout="constrained"
    )
    vmax_tv = float(tv.max()) or 1.0
    vmax_in = float(np.abs(din).max()) or 1.0
    for si, span in enumerate(spans):
        ax = axes[0, si]
        im = ax.imshow(tv[:, :, si].T, aspect="auto", cmap="viridis", vmin=0, vmax=vmax_tv, interpolation="nearest")
        ax.set_title(SPAN_LABELS.get(span, span), fontsize=12)
        if si == n_spans - 1:
            cbar = fig.colorbar(im, ax=axes[0, :].tolist(), fraction=0.025, pad=0.015)
            cbar.set_label("TV 距离（0–1）")
        ax2 = axes[1, si]
        im2 = ax2.imshow(din[:, :, si].T, aspect="auto", cmap="RdBu_r", vmin=-vmax_in, vmax=vmax_in, interpolation="nearest")
        if si == n_spans - 1:
            cbar2 = fig.colorbar(im2, ax=axes[1, :].tolist(), fraction=0.025, pad=0.015)
            cbar2.set_label("B − A 注意力质量")
        for ax_ in (ax, ax2):
            ax_.set_xticks(range(n_layers))
            ax_.set_xticklabels(layers, fontsize=8)
            ax_.set_yticks(range(n_heads))
            ax_.set_yticklabels([str(h) for h in range(n_heads)], fontsize=7)
            for boundary in range(1, n_heads):
                ax_.axhline(boundary - 0.5, color="white", lw=0.3, alpha=0.6)
    for ax in axes[1, :]:
        ax.set_xlabel("层")
    axes[0, 0].set_ylabel("头（出：该 span 看向别处）")
    axes[1, 0].set_ylabel("头（入：final 看向该 span）")
    fig.suptitle(
        f"{MODEL_LABELS.get(model_id, model_id)}：4 个关键 span 的 head×layer 注意力差异（B − A，{used} 个家族平均）\n"
        "上：该 span 注意力分布的 TV 距离（A/B 之间有多大比例被重新分配） · 下：最终预测位投向该 span 的质量差（红=B 更多，蓝=A 更多）",
        fontsize=11,
    )
    out = ROOT / "outputs" / "figures" / model_id / "span_head_layer_diff.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all", choices=("all", "qwen35-4b", "qwen35-9b"))
    args = parser.parse_args()
    chosen = ["qwen35-4b", "qwen35-9b"] if args.model == "all" else [args.model]
    for model_id in chosen:
        plot_model(model_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
