# Agent 部署说明：NegDisj → 新服务器

面向自动执行的 agent。目标：在新机器上拿到可用代码，尤其是 `qwen35_9b_fact_first_disj_mech/`（Qwen3.5-9B · fact-first · 命题析取机制实验包）。

---

## 0. 先读结论（范围）

| 在 GitHub 私有库里 | 不在 Git 里（需另传或重跑） |
|---|---|
| 仓库初始内容 + `qwen35_9b_fact_first_disj_mech/`（commit `3d6c69a`） | `*.npy` 隐藏状态（约 1.3GB） |
| 包内数据、准确率结果、敏感度 CSV/图、sink 结果/图/报告 | 工作区大量未提交文件：`src/negpilot/probe/`、`pilot_runs/...-v33/`、`reports/`、`results/` 等原路径副本 |
| 包内 `shared_src/negpilot/` 最小依赖快照 | 模型权重 |

**只查阅/核对 9B 析取机制实验 → 克隆仓库即可。**  
**要按原脚本路径复跑敏感度/sink → 还需模型 +（可选）npy，并改路径或对齐目录布局。**

Remote：`https://github.com/sundowner-miles/NegDisj.git`（private）  
目标 commit：`3d6c69a`（或 `main` 最新若已包含该提交）

---

## 1. 新服务器前置条件

执行前检查并满足：

```bash
# GPU（复跑需要；只读结果可不要求）
nvidia-smi

# 磁盘：代码 ~数百 MB；9B 权重约 18GB+；可选 npy 1.3GB
df -h .

# Python
python3 --version   # 需要 >= 3.10

# Git + 私有库认证（任选其一已配置）
# - gh auth / PAT / SSH key
git --version
```

建议工作根目录（可改，下文用 `WORK`）：

```bash
export WORK=/root/autodl-tmp          # 或新机器上的等价路径
mkdir -p "$WORK"
cd "$WORK"
```

---

## 2. 克隆私有仓库（必做）

```bash
cd "$WORK"
# HTTPS + PAT 示例：推送/拉取时用 token 作密码
git clone https://github.com/sundowner-miles/NegDisj.git negdisj
cd negdisj
git checkout 3d6c69a   # 或: git checkout main && git pull
git log -1 --oneline
test -d qwen35_9b_fact_first_disj_mech && echo OK_PACKAGE
```

验收：

```bash
test -f qwen35_9b_fact_first_disj_mech/README.md
test -f qwen35_9b_fact_first_disj_mech/02_accuracy/results/qwen35-9b-formal/scored.jsonl
test -f qwen35_9b_fact_first_disj_mech/04_attention_sink/report/cumulative_attention_sink_qwen35_9b_report.md
test ! -f qwen35_9b_fact_first_disj_mech/03_sensitivity/hidden_states/disjunction.npy \
  && echo "EXPECTED: npy not in git"
```

---

## 3. Python 依赖（必做）

```bash
cd "$WORK/negdisj"
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[eval]"
# 敏感度 / sink 还常用：
pip install numpy matplotlib
# 模型推理（按机器 CUDA 选对的 torch 轮子）
pip install torch transformers accelerate
# 数据生成需要：
pip install 'z3-solver>=4.12'
```

可选：`causal_conv1d`、`flash-linear-attention`（Qwen3.5 hybrid 加速；没有也能跑，只是更慢）。

---

## 4. 模型权重（复跑必做；只读可跳过）

脚本默认硬编码：

```text
/root/autodl-tmp/models/Qwen/Qwen3.5-9B
```

任选其一：

**A. 对齐路径（推荐，少改代码）**

```bash
mkdir -p /root/autodl-tmp/models/Qwen
# 从本机、对象存储或 ModelScope/HF 放到该目录
# 验收：
test -f /root/autodl-tmp/models/Qwen/Qwen3.5-9B/config.json
```

**B. 改代码里的路径**

- `qwen35_9b_fact_first_disj_mech/04_attention_sink/code/cumulative_sink_qwen35_9b.py` → `MODEL`
- `qwen35_9b_fact_first_disj_mech/03_sensitivity/code/underdet_sensitivity.py` → `MODELS["qwen35-9b"]`
- 以及 `shared_src/` 里对应副本（若用 shared_src 跑）

显存：9B bfloat16 约需 ≥20GB；一次只加载一个模型。

---

## 5. 补传未进 Git 的大文件（可选）

### 5.1 敏感度 hidden states（1.3GB）

源机器（当前 AutoDL）路径：

```text
/root/autodl-tmp/negdisj/reports/underdet_sensitivity/hidden_states/qwen35-9b/disjunction.npy
# 或包内硬链接：
/root/autodl-tmp/negdisj/qwen35_9b_fact_first_disj_mech/03_sensitivity/hidden_states/disjunction.npy
```

新机器：

```bash
DEST="$WORK/negdisj/qwen35_9b_fact_first_disj_mech/03_sensitivity/hidden_states"
mkdir -p "$DEST"
# 例：scp / rsync 从源机拷入
# scp user@source:.../disjunction.npy "$DEST/"
# 同时带上 axis 元数据（已在 git 里，一般已有）：
test -f "$DEST/disjunction.axis.json"
ls -lh "$DEST/disjunction.npy"
```

没有 npy 时：CSV/图/报告仍可读；只有要重算距离时才需要。

### 5.2 若还需要「原仓库路径」下的全量工作区

GitHub **没有**这些未提交目录。从源机打包同步（agent 在有 SSH 时执行）：

```bash
# 在源机打包（示例：机制相关最小集）
cd /root/autodl-tmp/negdisj
tar --exclude='__pycache__' --exclude='*.pyc' -cvf /tmp/negdisj_extra.tar \
  src/negpilot/probe \
  src/negpilot/v2eval/prompts/logical_reasoning_v3_prop_v33.txt \
  data/negdisj/fact_first_8case_prop \
  data/negdisj/probe_fact_first_disj \
  pilot_runs/negdisj-fact-first-8case-prop-v33/qwen35-9b-formal \
  reports/underdet_sensitivity \
  results/cumulative_sink_qwen35_9b \
  figures/cumulative_sink_qwen35_9b \
  reports/cumulative_attention_sink_qwen35_9b_report.md

# 新机器解压到克隆出的 negdisj 根目录
# scp ... /tmp/negdisj_extra.tar → 新机
cd "$WORK/negdisj"
tar -xvf /path/to/negdisj_extra.tar
```

若只做包内查阅，**跳过 5.2**。

---

## 6. 部署后怎么用

### 6.1 只读整理包（默认）

```bash
cd "$WORK/negdisj/qwen35_9b_fact_first_disj_mech"
sed -n '1,80p' README.md
sed -n '1,80p' 02_accuracy/results/SUMMARY_qwen35_9b.md
sed -n '1,80p' 03_sensitivity/results/SUMMARY_qwen35_9b_disjunction.md
sed -n '1,40p' 04_attention_sink/report/cumulative_attention_sink_qwen35_9b_report.md
```

### 6.2 用包内 shared_src 重新生成数据

```bash
cd "$WORK/negdisj/qwen35_9b_fact_first_disj_mech"
export PYTHONPATH="$PWD/shared_src"
export OMP_NUM_THREADS=4
# 注意：fact_first_8case_prop.main() 默认写回「仓库根」下 data/...；
# 包内副本若路径仍指向 parents[3]，需在仓库根执行：
cd "$WORK/negdisj"
PYTHONPATH=qwen35_9b_fact_first_disj_mech/shared_src:src OMP_NUM_THREADS=4 \
  python -c "from negpilot.negdisj.fact_first_8case_prop import main; main()"
```

### 6.3 复跑准确率（v33 · 仅 9B）

优先用仓库已提交的 `src`（若 5.2 已同步）或包内入口：

```bash
cd "$WORK/negdisj"
source .venv/bin/activate
export OMP_NUM_THREADS=4
export PYTHONPATH=src:qwen35_9b_fact_first_disj_mech/shared_src
python qwen35_9b_fact_first_disj_mech/02_accuracy/code/run_qwen35_9b_v33.py
```

结果已在 `02_accuracy/results/qwen35-9b-formal/`；无非要求复现，勿覆盖。

### 6.4 复跑敏感度 / sink

脚本内部 `ROOT = Path(__file__).resolve().parents[3]`，且模型/数据路径写死为 `/root/autodl-tmp/negdisj/...`。

**条件**：仓库位于 `/root/autodl-tmp/negdisj`，模型在 `/root/autodl-tmp/models/Qwen/Qwen3.5-9B`，且 5.2 已补齐 `data/`、`pilot_runs/`、`src/negpilot/probe/`。

```bash
cd /root/autodl-tmp/negdisj
source .venv/bin/activate
export PYTHONPATH=src
export OMP_NUM_THREADS=4
# 敏感度（会写 reports/underdet_sensitivity；耗时长）
# python -m negpilot.probe.underdet_sensitivity
# sink 全流程
python -m negpilot.probe.cumulative_sink_qwen35_9b all
```

若 `WORK` 不是 `/root/autodl-tmp`：先批量替换路径或设符号链接：

```bash
# 示例：把新位置链到脚本期望路径
sudo mkdir -p /root/autodl-tmp
sudo ln -sfn "$WORK/negdisj" /root/autodl-tmp/negdisj
sudo ln -sfn "$WORK/models" /root/autodl-tmp/models   # 按实际调整
```

---

## 7. Agent 验收清单

按顺序打勾：

1. [ ] `git clone` 私有库成功，`HEAD` ≥ `3d6c69a`
2. [ ] 存在 `qwen35_9b_fact_first_disj_mech/` 四段目录与 README
3. [ ] `02_accuracy/results/qwen35-9b-formal/metrics.json` 可读，accuracy ≈ 0.478
4. [ ] `04_attention_sink/results/baseline_match.json` 为 480/480
5. [ ] （可选）venv + `pip install -e ".[eval]"` 成功
6. [ ] （复跑）9B 权重路径可用，`nvidia-smi` 正常
7. [ ] （可选）`disjunction.npy` 已就位或明确跳过

失败时优先查：私有库认证、磁盘、CUDA/`torch` 是否匹配、路径是否仍指向 `/root/autodl-tmp`。

---

## 8. 源机器一键信息（给对端 agent）

```text
Repo: https://github.com/sundowner-miles/NegDisj.git (private)
Commit: 3d6c69a
Package: qwen35_9b_fact_first_disj_mech/
Model default: /root/autodl-tmp/models/Qwen/Qwen3.5-9B
Missing from git: **/hidden_states/*.npy (~1.3GB)
Source npy: /root/autodl-tmp/negdisj/reports/underdet_sensitivity/hidden_states/qwen35-9b/disjunction.npy
OMP_NUM_THREADS=4
PYTHONPATH=src
One model on GPU at a time
Do not regenerate scored jsonl / change gold or prompt unless asked
```

---

## 9. 不要做的事

- 不要对 `main`/`master` force push
- 不要提交 `.npy`、完整模型权重、`.env` / token
- 不要改 `formal_families300.jsonl` 的 gold / sample_id
- 不要在未对齐路径时直接跑 sink（会找不到 scored / splits）
