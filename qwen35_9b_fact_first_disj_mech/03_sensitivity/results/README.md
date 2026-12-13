# 逐层欠定敏感度

运行：`OMP_NUM_THREADS=4 PYTHONPATH=src python3 -m negpilot.probe.underdet_sensitivity`。

对比配对是家族内只翻转事实极性的 A/B、E/F、C/D、G/H。严格表面基线为 0。参照是同一查询字母的下一个家族。

隐藏状态在 `hidden_states/{model}/{form}.npy`，轴说明在同目录的 `axis.json`。
