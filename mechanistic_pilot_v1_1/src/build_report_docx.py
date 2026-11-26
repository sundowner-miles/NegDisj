"""Build the formal mechanistic report as a DOCX with embedded figures."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "reports" / "mechanistic_report_v1_1.docx"

MUTED = RGBColor(0x5C, 0x6B, 0x7A)
ACCENT = RGBColor(0x0F, 0x6B, 0x5C)


def add_heading(doc: Document, text: str, level: int) -> None:
    doc.add_heading(text, level=level)


def add_para(doc: Document, text: str, bold_prefix: str | None = None) -> None:
    p = doc.add_paragraph()
    if bold_prefix and text.startswith(bold_prefix):
        run = p.add_run(bold_prefix)
        run.bold = True
        p.add_run(text[len(bold_prefix):])
    else:
        p.add_run(text)


def add_bullet(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def add_note(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.color.rgb = MUTED
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)


def add_figure(doc: Document, path: Path, caption: str, width: float = 15.5) -> None:
    if not path.is_file():
        doc.add_paragraph(f"[缺失图像 {path}]", style="List Bullet")
        return
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = MUTED
    cap.paragraph_format.space_after = Pt(10)


def build() -> None:
    doc = Document()
    core = doc.core_properties
    core.title = "Mechanistic Pilot v1.1 机制分析报告"
    core.author = "negation-pilot"

    # Base style
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Title
    title = doc.add_heading("否定析取 A/B 机制分析报告", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run("Mechanistic Pilot v1.1 · 正式运行 · 2026-11-23")
    run.font.color.rgb = MUTED
    run.font.size = Pt(10)

    doc.add_paragraph()

    # ---------- 1 ----------
    add_heading(doc, "1. 实验设置", 1)
    add_para(doc, "样本：50 个 formal 家族，每个家族一条 A、一条 B，共 100 条。抽样种子 20261122，按家族随机抽取，不按历史对错分层。")
    add_para(doc, "结构：A 的 Fact 为 Q(q)，B 的 Fact 为 ¬Q(q)；两者的 Rule 同为 ¬Q(q) ∨ X(q)，Query 同为 X(q)。A 金标 TRUE，B 金标 UNKNOWN。")
    add_para(doc, "生成：prompt v3.0，do_sample=false，max_new_tokens=8，贪心解码，enable_thinking=false。4B、9B 为 BF16 transformers；27B 为 Q4_K_M GGUF + llama-server。")
    add_para(doc, "实验单位是 family，A/B 是配对样本，不是 100 个独立样本。")
    add_heading(doc, "1.1 内部状态提取（4B / 9B）", 2)
    add_bullet(doc, "默认 attention 实现为 SDPA，不返回权重。正式标签与残差来自 SDPA 前向。")
    add_bullet(doc, "attention 权重来自另一次 eager 前向。两模型各抽查 4 条，eager 与 SDPA 生成文本一致（4/4）。")
    add_bullet(doc, "full attention 层为 3、7、11、15、19、23、27、31；其余 24 层为 linear attention，无 attention 矩阵。")
    add_bullet(doc, "Logit Lens：取每个 block 输出，再过最终 RMSNorm（Qwen3.5 含 1+weight 缩放）与 lm_head，对 TRUE、FALSE、UNKNOWN 三个无前导空格单 token 做三类归一化。")
    add_bullet(doc, "残差按语义 span 取均值（否定号、个体、析取符常与相邻字符共用 token）。A/B 按 span 对齐。")
    add_note(doc, "Logit Lens 是诊断性读数：中间层 logits 不是模型的真实决策，层间变化不等于因果机制。")

    # ---------- 2 ----------
    add_heading(doc, "2. 生成结果", 1)
    add_para(doc, "三个模型在 A 上全部答对（金标 TRUE）。三个模型在 B 上全部答错（金标 UNKNOWN，模型全部输出 TRUE 或少量 FALSE）。金标一致数均为 50/100。")
    table = doc.add_table(rows=1, cols=4)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    for i, h in enumerate(["模型", "A（金标 TRUE）", "B（金标 UNKNOWN）", "金标一致"]):
        hdr[i].text = h
    for row in [
        ("Qwen3.5-4B", "TRUE ×50", "TRUE ×50", "50/100"),
        ("Qwen3.5-9B", "TRUE ×50", "TRUE ×48，FALSE ×2（f000264、f000265）", "50/100"),
        ("Qwen3.8-27B", "TRUE ×50", "TRUE ×50", "50/100"),
    ]:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = v
    doc.add_paragraph()
    add_note(doc, "没有无效输出。没有模型把 B 答成 UNKNOWN，因此“正确 B vs 错误 B”的机制对照没有正确组，不做组间差异结论。")

    # ---------- 3 ----------
    add_heading(doc, "3. Logit Lens", 1)
    add_para(doc, "图 1 为三模型在 B 上的 TRUE−UNKNOWN margin 均值曲线（正值偏向 TRUE；27B 无内部状态，不在图中）。")
    add_figure(doc, FIG / "three_model_b_margin.png", "图 1 · B 样本 TRUE−UNKNOWN margin（均值，按层）", width=15.0)

    add_heading(doc, "3.1 Qwen3.5-4B", 2)
    add_para(doc, "A 与 B 的曲线在前 20 层几乎重合，一起摆动。第 13 层 margin 均值降到约 −4.5（偏向 UNKNOWN），第 23 层两边同时翻转为正（A +6.84，B +5.44）。此后 B 的 margin 始终为正，末层均值 +3.98（TRUE 概率 0.967，UNKNOWN 0.019）。")
    add_para(doc, "B 的 UNKNOWN 倾向在中间层出现过，但在第 23 层被压回。A 与 B 的曲线高度一致，说明极性差异在三类读数上几乎没有把 A 与 B 分开。")
    add_figure(doc, FIG / "qwen35-4b/ab_three_way.png", "图 2 · 4B A/B 三类答案倾向（均值，按层）")
    add_figure(doc, FIG / "qwen35-4b/margin_true_unknown.png", "图 3 · 4B TRUE−UNKNOWN margin（均值，按层）")
    add_figure(doc, FIG / "qwen35-4b/a_true_b_unknown.png", "图 4 · 4B A 的 TRUE 倾向 vs B 的 UNKNOWN 倾向")
    add_figure(doc, FIG / "qwen35-4b/predicted_class.png", "图 5 · 4B 各层三类 argmax 占比")

    add_heading(doc, "3.2 Qwen3.5-9B", 2)
    add_para(doc, "9B 比 4B 更早维持 TRUE：第 3 层起 margin 均值就稳定在 +3 上下。但 A 与 B 的曲线在第 27 层才明显分离：B 在第 27–29 层均值翻转为负（−1.12 / −1.56 / −0.40，偏向 UNKNOWN），第 30 层又回到正，末层 +1.97。")
    add_para(doc, "这是本批样本里最接近“B 建立 UNKNOWN 倾向”的读数，但它只持续 3 层、且随后消失，最终输出仍为 TRUE。不能把第 27 层的读数描述为模型已完成判断。")
    add_figure(doc, FIG / "qwen35-9b/ab_three_way.png", "图 6 · 9B A/B 三类答案倾向（均值，按层）")
    add_figure(doc, FIG / "qwen35-9b/margin_true_unknown.png", "图 7 · 9B TRUE−UNKNOWN margin（均值，按层）")
    add_figure(doc, FIG / "qwen35-9b/a_true_b_unknown.png", "图 8 · 9B A 的 TRUE 倾向 vs B 的 UNKNOWN 倾向")
    add_figure(doc, FIG / "qwen35-9b/predicted_class.png", "图 9 · 9B 各层三类 argmax 占比")

    add_heading(doc, "3.3 正确 B / 错误 B", 2)
    add_para(doc, "本批没有正确 B（无 UNKNOWN 输出）。两模型均只有错误组，b_outcome 图只有一条曲线，不做差异结论。")
    add_figure(doc, FIG / "qwen35-4b/b_outcome_margin.png", "图 10 · 4B B 分组 margin（仅错误组）", width=14.0)
    add_figure(doc, FIG / "qwen35-9b/b_outcome_margin.png", "图 11 · 9B B 分组 margin（仅错误组；2 条 FALSE 并入错误组）", width=14.0)

    # ---------- 4 ----------
    add_heading(doc, "4. Residual Stream", 1)
    add_para(doc, "对每个家族计算 Δh = h_B − h_A（按语义 span 对齐），报告余弦距离与 L2 距离。A 没有事实否定 span，因此该角色不参与配对。")
    add_heading(doc, "4.1 热图", 2)
    add_para(doc, "两模型最后一层的余弦距离都以事实谓词最大（4B 0.106，9B 0.109），规则左否定次之（4B 0.063，9B 0.042），查询谓词最小（约 0.003）。事实极性差异主要停留在 Fact 区域，向 Rule 与 Query 衰减。")
    add_figure(doc, FIG / "qwen35-4b/residual_cosine_distance.png", "图 12 · 4B 层 × 语义角色 A/B 余弦距离", width=14.5)
    add_figure(doc, FIG / "qwen35-4b/residual_l2_distance.png", "图 13 · 4B 层 × 语义角色 A/B L2 距离", width=14.5)
    add_figure(doc, FIG / "qwen35-9b/residual_cosine_distance.png", "图 14 · 9B 层 × 语义角色 A/B 余弦距离", width=14.5)
    add_figure(doc, FIG / "qwen35-9b/residual_l2_distance.png", "图 15 · 9B 层 × 语义角色 A/B L2 距离", width=14.5)
    add_heading(doc, "4.2 角色曲线与最终位置", 2)
    add_para(doc, "最终预测位置（即将生成第一个答案 token 处）末层余弦距离：4B 约 0.023，9B 约 0.022。L2 绝对值不可跨模型比较（hidden 2560 vs 4096）。")
    add_figure(doc, FIG / "qwen35-4b/residual_role_curves.png", "图 16 · 4B 选定角色 A/B 余弦距离曲线")
    add_figure(doc, FIG / "qwen35-9b/residual_role_curves.png", "图 17 · 9B 选定角色 A/B 余弦距离曲线")
    add_figure(doc, FIG / "qwen35-4b/final_position_ab.png", "图 18 · 4B 最终位置 A/B 差异", width=14.0)
    add_figure(doc, FIG / "qwen35-9b/final_position_ab.png", "图 19 · 9B 最终位置 A/B 差异", width=14.0)
    add_heading(doc, "4.3 个体绑定", 2)
    add_para(doc, "对 FACT.individual↔RULE.left.individual、RULE.right.individual↔QUERY.individual 计算层内余弦相似度。两条链接的表示在多数层较接近，但高余弦相似度只表示向量接近，不证明模型已完成正确逻辑绑定。")
    add_figure(doc, FIG / "qwen35-4b/individual_binding.png", "图 20 · 4B 个体 span 余弦相似度")
    add_figure(doc, FIG / "qwen35-9b/individual_binding.png", "图 21 · 9B 个体 span 余弦相似度")

    # ---------- 5 ----------
    add_heading(doc, "5. Attention", 1)
    add_para(doc, "attention 仅覆盖 8 个 full attention 层，来自 eager 前向。Fact→Rule、Rule→Query 两个方向为 0，因为因果掩码不允许位置看未来 token；有效读数是后向（Query→Fact、final→Fact/Rule/Query）。")
    add_para(doc, "第 31 层 B 上，query→fact 质量约 0.083（两模型一致）；final→fact / rule / query 均在 0.005–0.007。否定相关方向（final→fact_negation、final→rule_left_negation）在末层很小（约 0.001–0.004）。")
    add_para(doc, "A/B 对比图里两条曲线几乎重合。由于没有正确 B，无法回答“错误 B 是否更关注右侧结论”这一对照问题。")
    add_figure(doc, FIG / "qwen35-4b/attention_span_heatmap.png", "图 22 · 4B B 样本语义方向 × full attention 层 attention mass")
    add_figure(doc, FIG / "qwen35-4b/attention_AB_comparison.png", "图 23 · 4B final→fact A/B 对比", width=14.0)
    add_figure(doc, FIG / "qwen35-4b/attention_negation_focus.png", "图 24 · 4B B：最终位置对否定与规则右谓词", width=14.0)
    add_figure(doc, FIG / "qwen35-9b/attention_span_heatmap.png", "图 25 · 9B B 样本语义方向 × full attention 层 attention mass")
    add_figure(doc, FIG / "qwen35-9b/attention_AB_comparison.png", "图 26 · 9B final→fact A/B 对比", width=14.0)
    add_figure(doc, FIG / "qwen35-9b/attention_negation_focus.png", "图 27 · 9B B：最终位置对否定与规则右谓词", width=14.0)
    add_note(doc, "单头、单层的发现视为探索性结果。attention mass 的大小不能直接解读为模型理解或忽略否定。")

    # ---------- 6 ----------
    add_heading(doc, "6. 27B", 1)
    add_para(doc, "27B 为 GGUF Q4_K_M，经 llama-server 生成。当前服务路径不提供 residual 与 attention weights，因此没有 27B 的 Logit Lens / residual / attention 图。")
    add_bullet(doc, "生成：A 50/50 TRUE，B 50/50 TRUE。")
    add_bullet(doc, "tokenizer 对齐 100/100 条 prompt span 均落到 token。A 199 token，B 200 token。")
    add_bullet(doc, "TRUE / FALSE / UNKNOWN 无前缀 token id 与 4B/9B 相同：19986 / 29362 / 49649。析取号 ∨ 为两个字节 token。")

    # ---------- 7 ----------
    add_heading(doc, "7. 结果如何对应研究问题", 1)
    add_para(doc, "以下只陈述本批 50 个家族上能观察到的内容，不做机制结论。")
    add_bullet(doc, "RQ1（内部区分 A/B 极性）：残差上，事实谓词位置的 A/B 余弦距离最大，差异集中在 Fact 区域；Logit Lens 的 A/B 三类曲线高度重合，三类读数上没有明显分离。")
    add_bullet(doc, "RQ2（差异是否传播到 Rule/Query）：残差距离从 Fact 向 Rule、Query 衰减，查询谓词最小；传播弱。")
    add_bullet(doc, "RQ3（逐层三类倾向）：4B 在中间层短暂偏向 UNKNOWN，第 23 层转 TRUE；9B 的 B 在第 27–29 层短暂偏向 UNKNOWN 后转回 TRUE。")
    add_bullet(doc, "RQ4（是否把已满足的左侧析取项转为对右侧的支持）：末层 B 的 TRUE margin 为正、输出全为 TRUE，与这种错误方向一致，但 Logit Lens 不能单独给出因果解释。")
    add_bullet(doc, "RQ5（正确 B vs 错误 B）：本批无正确 B，对照无法进行。")
    add_bullet(doc, "RQ6（个体绑定）：两条个体链接的余弦相似度较高，但高相似度不等于正确绑定。")

    # ---------- 8 ----------
    add_heading(doc, "8. 局限", 1)
    add_bullet(doc, "样本只有 50 个家族；A/B 配对，不能当作 100 个独立样本。")
    add_bullet(doc, "否定号、个体、析取符与相邻字符共用 token，hidden state 包含相邻字符信息。")
    add_bullet(doc, "24 层 linear attention 无 attention 矩阵；attention 只来自 8 个 full attention 层。")
    add_bullet(doc, "eager 与 SDPA 的生成文本在抽查的 4 条上一致，但 attention 与生成来自不同实现路径。")
    add_bullet(doc, "跨模型只比较归一化 margin、相对距离与 attention mass。")
    add_bullet(doc, "27B 无内部状态提取。")

    doc.add_paragraph()
    end = doc.add_paragraph()
    end.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = end.add_run("图源：outputs/figures/ · 数据：outputs/runs/ · 抽样种子 20261122")
    run.font.color.rgb = MUTED
    run.font.size = Pt(9)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    build()
