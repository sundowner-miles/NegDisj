# negdisj

Negated-disjunction (A–D) families for classical entailment: dataset generation, surface controls, one-word and trace evaluation, token-position / attention-sink audits, and a mechanistic pilot on formal A/B pairs.

This project was split out of `negation-pilot`. It keeps the `negpilot` Python package name for import compatibility.

## Layout

```text
negdisj/
├── src/negpilot/
│   ├── ast.py / semantics.py / schema.py   # AST + Z3 labels
│   ├── negdisj/                            # generator + controls
│   ├── evalkit/                            # scoring / report runners
│   └── v2eval/                             # prompts, LocalQwen, parser
├── data/negdisj/                           # 300-family datasets
├── pilot_runs/                             # predictions + scored.jsonl
├── reports/                                # accuracy / sink reports
├── mechanistic_pilot_v1_1/                 # residual / attention / logit lens
├── configs/                                # shared YAML + negdisj.yaml
├── tests/
├── generate_negdisj.py
└── pyproject.toml
```

## Datasets

Each variant has `formal_families300.jsonl` and `symbol_families300.jsonl` (300 families × cases A–D = 1200 rows). Labels: TRUE 300 / UNKNOWN 600 / FALSE 300. Seed `20261119`. Domain is a singleton `{n}`; every KB is one ground fact plus one binary disjunction; every query is positive `M(n)`.

| Directory | Version | What changed |
|---|---|---|
| `data/negdisj/` | `negdisj-abcd-v1` | Fact then rule (base) |
| `data/negdisj/rule_first/` | `…-rule-first` | Rule then fact |
| `data/negdisj/rule_first_swap_disjuncts/` | `…-rule-first-swap-disjuncts` | Rule first + OR sides swapped |
| `data/negdisj/fact_leading_neg/` | `…-fact-leading-neg` | Fact first; every fact starts with `¬` (`W` → `¬¬W`) |

Base templates (fact-first):

| Case | KB | Query | Gold |
|---|---|---|---|
| A | `W(n).` / `¬W ∨ M.` | `M(n)` | TRUE |
| B | `¬W(n).` / `¬W ∨ M.` | `M(n)` | UNKNOWN |
| C | `W(n).` / `W ∨ ¬M.` | `M(n)` | UNKNOWN |
| D | `¬W(n).` / `W ∨ ¬M.` | `M(n)` | FALSE |

AST is the source of truth. Z3 (`z3-solver`) independently verifies stored labels.

## Models (local paths)

| Id | Weights | Backend |
|---|---|---|
| `qwen35-4b` | `/root/autodl-tmp/models/Qwen/Qwen3.5-4B` | transformers, BF16 |
| `qwen35-9b` | `/root/autodl-tmp/models/Qwen/Qwen3.5-9B` | transformers, BF16 |
| `qwen38-27b` | `.../Qwen3.8-27B-UD-Q4_K_M.gguf` | llama-server, Q4_K_M |

Default decode: prompt v3, greedy, `max_new_tokens=8`, `enable_thinking=false`, seed `20261116`. Gold is joined after prediction.

## Code entry points

```bash
# regenerate base families
PYTHONPATH=src python generate_negdisj.py

# rebuild controls from existing JSONL
PYTHONPATH=src python -m negpilot.negdisj.rule_first
PYTHONPATH=src python -m negpilot.negdisj.disjunct_swap
PYTHONPATH=src python -m negpilot.negdisj.fact_leading_neg

# one-word eval (base / rule-first)
OMP_NUM_THREADS=4 PYTHONPATH=src python -m negpilot.evalkit.negdisj_eval --model all
OMP_NUM_THREADS=4 PYTHONPATH=src python -m negpilot.evalkit.negdisj_rule_first_eval --model all

# case-B traces
PYTHONPATH=src python -m negpilot.evalkit.negdisj_b_trace ...

# token position + attention sink (4B/9B sink; 27B positions only)
PYTHONPATH=src:mechanistic_pilot_v1_1/src python mechanistic_pilot_v1_1/src/fact_first_audit.py positions --dataset fact
PYTHONPATH=src:mechanistic_pilot_v1_1/src python mechanistic_pilot_v1_1/src/fact_first_audit.py sink --model qwen35-4b --dataset fact

# mechanistic formal run (requires MECHANISTIC_FORMAL_RUN=1)
MECHANISTIC_FORMAL_RUN=1 OMP_NUM_THREADS=4 \
  PYTHONPATH=mechanistic_pilot_v1_1/src:src \
  python mechanistic_pilot_v1_1/src/formal_run.py --model all
```

## Existing results

**One-word v3**

- `pilot_runs/negdisj-v3/` + `reports/negdisj/` — base fact-first
- `pilot_runs/negdisj-rule-first-v3/` + `reports/negdisj_rule_first/` — rule-first

**Traces (30 shared case-B items)**

- `pilot_runs/negdisj-b-trace/` — reasoning first
- `pilot_runs/negdisj-b-trace-answer-first/` — answer first

**Position / sink**

- `reports/fact_first_position_sink/`
- `reports/rule_first_position_sink/`

**Mechanistic pilot v1.1** (50 formal families, seed `20261122`, cases A/B)

- `mechanistic_pilot_v1_1/data/` — selected families, spans, alignments
- `mechanistic_pilot_v1_1/outputs/` — per-sample residual / attention / lens
- `mechanistic_pilot_v1_1/reports/formal_results.md`

27B GGUF supports generation and tokenizer alignment only; residual and attention need HF weights.

## Config

- `configs/negdisj.yaml` — dataset paths, model paths, decode settings
- `configs/pilot.yaml` and other YAML files — inherited shared configs from the parent pilot
- `mechanistic_pilot_v1_1/config/` — mechanistic experiment / model / prompt pointers

## Tests

```bash
PYTHONPATH=src python -m pytest tests -q
```

## Dependencies

- Required: Python ≥ 3.10, `z3-solver`, `PyYAML`
- Eval / mechanism: `torch`, `transformers`, `matplotlib`; 27B needs a built `llama-server`

Package is importable via `PYTHONPATH=src` (and `mechanistic_pilot_v1_1/src` when using that tree). It is not assumed to be `pip install`-ed.
