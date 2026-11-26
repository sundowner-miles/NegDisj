"""One-sample residual figure with the prompt's spans on the x axis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import numpy.linalg as la
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FONT = "/root/.cache/fonts/NotoSansSC-Regular.otf"
if Path(FONT).is_file():
    fm.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = fm.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False

SAMPLE = "f000264"
MODEL = "qwen35-9b"


def cosd(a: np.ndarray, b: np.ndarray) -> float:
    d = la.norm(a) * la.norm(b)
    return 1 - float(a @ b / d) if d else float("nan")


def main() -> None:
    spans = [json.loads(r) for r in (ROOT / "data/semantic_spans.jsonl").read_text().splitlines()]
    rec = next(r for r in spans if r["sample_id"] == f"{SAMPLE}-B" and r["model_id"] == MODEL)
    span_text = {s["span_id"]: s["text"] for s in rec["spans"] if s["region"] != "OUTPUT"}

    za = np.load(ROOT / f"outputs/runs/{MODEL}/{SAMPLE}-A/residual.npz")
    zb = np.load(ROOT / f"outputs/runs/{MODEL}/{SAMPLE}-B/residual.npz")
    va, vb = za["vectors"].astype("float32"), zb["vectors"].astype("float32")
    pa, pb = za["present"], zb["present"]
    roles = [str(r) for r in za["roles"]]

    mat = np.full((len(roles), 32), np.nan)  # span × layer
    for l in range(32):
        for i in range(len(roles)):
            if pa[l, i] and pb[l, i]:
                mat[i, l] = cosd(va[l, i], vb[l, i])

    region_color = {"FACT": "#0f6b5c", "RULE": "#1f6fb2", "QUERY": "#b23b3b", "FINAL": "#7a4fb0"}

    def region_of(role: str) -> str:
        if role.startswith("fact"):
            return "FACT"
        if role.startswith("rule"):
            return "RULE"
        if role.startswith("query"):
            return "QUERY"
        return "FINAL"

    n_show = len(roles)
    fig = plt.figure(figsize=(12, 8.6))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[0.5, 12], height_ratios=[3.4, 0.9],
        wspace=0.04, hspace=0.28,
    )
    ax_spans = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[0, 1], sharey=ax_spans)
    ax_cap = fig.add_subplot(gs[1, 1])
    ax_cap.axis("off")
    ax_cap.text(
        0.0, 0.95,
        "行 = 语义 span（与左侧 prompt 逐行对齐） · 列 = 层 · 颜色 = B − A 余弦距离（越亮越大）\n"
        "fact_negation 一行为灰：A 的 Fact 是 H(q)，没有否定号，无法与 B 的 ¬H(q) 配对。",
        va="top", fontsize=9, color="#444",
    )

    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, interpolation="nearest")
    ax.set_xticks([0, 8, 16, 24, 31])
    ax.set_xticklabels(["L0", "L8", "L16", "L24", "L31"])
    ax.set_xlabel("层")
    plt.setp(ax.get_yticklabels(), visible=False)
    ax.tick_params(axis="y", length=0)
    for i in range(1, n_show):
        ax.axhline(i - 0.5, color="white", lw=0.4, alpha=0.5)
    ax.set_title(f"样本 {SAMPLE}（Qwen3.5-9B）：语义 span × 层 的 A/B 余弦距离")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("B − A 余弦距离")

    # left strip: the prompt, row-aligned with the heatmap
    ax_spans.set_xlim(0, 1)
    ax_spans.set_ylim(n_show - 0.5, -0.5)  # match imshow rows
    ax_spans.set_yticks([])
    ax_spans.set_xticks([])
    for side in ("top", "right", "bottom", "left"):
        ax_spans.spines[side].set_visible(False)
    for i, role in enumerate(roles):
        reg = region_of(role)
        c = region_color[reg]
        label = span_text.get(role, "—")
        name = role
        if role == "fact_negation":
            ax_spans.add_patch(
                matplotlib.patches.FancyBboxPatch(
                    (0.02, i - 0.42), 0.96, 0.84,
                    boxstyle="round,pad=0.02", fc="#e4e4e4", ec="none",
                )
            )
            ax_spans.text(0.5, i + 0.14, "¬  fact_negation", ha="center", va="center", fontsize=8.5, color="#888")
            ax_spans.text(0.5, i - 0.2, "A 无此项", ha="center", va="center", fontsize=7, color="#999")
            continue
        ax_spans.add_patch(
            matplotlib.patches.FancyBboxPatch(
                (0.02, i - 0.42), 0.96, 0.84,
                boxstyle="round,pad=0.02", fc=c + "22", ec=c, lw=0.8,
            )
        )
        ax_spans.text(0.5, i - 0.13, label, ha="center", va="center", fontsize=10, color=c, fontweight="bold")
        ax_spans.text(0.5, i + 0.18, name, ha="center", va="center", fontsize=6.6, color="#555")

    out = ROOT / "outputs/figures/sample_span_alignment_f000264.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
