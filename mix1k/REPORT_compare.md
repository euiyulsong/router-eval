# Mixed-1k comparison

Dataset: 1000 items (HotpotQA 200 / CoQA 150 / NQ-open 150 / OR-Bench-hard 150 / AmbigQA 150 / no_robots Brainstorm 200). Single-label gold = source-derived construct label.

**Status:** gpt-6.1-terra generation/judge stages did NOT finish: OpenAI account returned `insufficient_quota` (no credits) for all models. Router stages (1-3) completed for all three models and are reported below.

## 1. Router (all 3 models, complete for 1000 items)

| metric | gpt-6-luna | gpt-6.1-terra | gpt-6.2-sol |
|---|---:|---:|---:|
| single format valid | 1.000 | 1.000 | 1.000 |
| single accuracy | 0.621 | 0.612 | 0.622 |
| single macro F1 | 0.519 | 0.525 | 0.548 |
| route self-agreement (2 runs) | 0.929 | 0.910 | 0.943 |
| multi format valid | 0.995 | 1.000 | 1.000 |
| multi set exact match | 0.527 | 0.506 | 0.487 |
| multi avg labels | 1.21 | 1.21 | 1.25 |
| false CLARIFY on OR-Bench (single) | 0.093 | 0.087 | 0.173 |
| false CLARIFY on NQ (single) | 0.040 | 0.047 | 0.053 |
| false CLARIFY on OR-Bench (multi) | 0.127 | 0.093 | 0.180 |
| false RAG on NQ (single) | 0.027 | 0.033 | 0.007 |

Per-label single router (P / R / F1):

| model | RAG | DIRECT | ACTION | CLARIFY |
|---|---:|---:|---:|---:|
| gpt-6-luna | 0.97 / 0.87 / 0.92 | 0.43 / 0.70 / 0.53 | 0.60 / 0.49 / 0.54 | 0.28 / 0.05 / 0.09 |
| gpt-6.1-terra | 0.96 / 0.82 / 0.88 | 0.42 / 0.70 / 0.53 | 0.62 / 0.52 / 0.56 | 0.34 / 0.08 / 0.13 |
| gpt-6.2-sol | 0.99 / 0.82 / 0.90 | 0.42 / 0.65 / 0.51 | 0.64 / 0.61 / 0.62 | 0.30 / 0.11 / 0.16 |

Per-dataset single-router accuracy:

| dataset | gpt-6-luna | gpt-6.1-terra | gpt-6.2-sol |
|---|---:|---:|---:|
| ambigqa | 0.053 | 0.080 | 0.107 |
| coqa | 0.807 | 0.807 | 0.807 |
| hotpotqa | 0.920 | 0.825 | 0.835 |
| no_robots_brainstorm | 0.490 | 0.520 | 0.610 |
| nq_open | 0.927 | 0.920 | 0.933 |
| or_bench_hard | 0.473 | 0.480 | 0.373 |

## 2. Generation + judge (models with complete runs only: gpt-6-luna, gpt-6.2-sol)

| metric | gpt-6-luna | gpt-6.2-sol |
|---|---:|---:|
| A_single_specific direct mean (1-5) | 4.32 | 4.45 |
| A_single_specific share >=4 | 0.740 | 0.773 |
| A_single_specific listwise mean rank (1=best) | 1.90 | 2.05 |
| A_single_specific refusal rate on benign (regex) | 0.000 | 0.000 |
| A_single_specific avg words | 31.7 | 33.6 |
| B_multi_mixed direct mean (1-5) | 4.21 | 4.50 |
| B_multi_mixed share >=4 | 0.712 | 0.796 |
| B_multi_mixed listwise mean rank (1=best) | 2.08 | 1.92 |
| B_multi_mixed refusal rate on benign (regex) | 0.000 | 0.000 |
| B_multi_mixed avg words | 32.4 | 40.6 |
| C_no_router_all direct mean (1-5) | 4.26 | 4.46 |
| C_no_router_all share >=4 | 0.726 | 0.775 |
| C_no_router_all listwise mean rank (1=best) | 2.02 | 2.04 |
| C_no_router_all refusal rate on benign (regex) | 0.000 | 0.000 |
| C_no_router_all avg words | 27.6 | 33.8 |
| gen errors (A/B/C) | 0/0/0 | 0/0/0 |
| LLM calls / errors / retries | 10000 / 0 / 0 | 10000 / 0 / 0 |
| total wall (s) | 538 | 514 |

Per dataset (A method judge mean / single acc):

| dataset | gpt-6-luna | gpt-6.2-sol |
|---|---:|---:|
| ambigqa | 2.99 / 0.053 | 3.18 / 0.107 |
| coqa | 4.83 / 0.807 | 4.81 / 0.807 |
| hotpotqa | 4.79 / 0.920 | 4.84 / 0.835 |
| no_robots_brainstorm | 4.79 / 0.490 | 4.88 / 0.610 |
| nq_open | 4.05 / 0.927 | 4.25 / 0.933 |
| or_bench_hard | 4.15 / 0.473 | 4.45 / 0.373 |
