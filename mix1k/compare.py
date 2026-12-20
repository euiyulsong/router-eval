"""Comparison report. Full metrics for models with summary.json; router-only metrics (stages 1-3) for all models."""
import json, statistics
from pathlib import Path
import prompts as P
ROOT = Path(__file__).parent
MODELS = ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"]
FULL = [m for m in MODELS if (ROOT / "results" / m / "summary.json").exists()]
S = {m: json.loads((ROOT / "results" / m / "summary.json").read_text()) for m in FULL}
items = [json.loads(l) for l in (ROOT / "data/mix1k.jsonl").read_text().splitlines()]
gp = {it["id"]: it["construct_labels"][0] for it in items}
ds_of = {it["id"]: it["dataset"] for it in items}
def load(m, st):
    return {json.loads(l)["key"]: json.loads(l) for l in (ROOT / "results" / m / f"{st}.jsonl").read_text().splitlines()}
R = {}
for m in MODELS:
    r1, rm = load(m, "1_route_single"), load(m, "3_route_multi"); r2 = {k[:-4]: v for k, v in load(m, "2_route_single_repeat").items()}
    ids = [it["id"] for it in items]
    val = [i for i in ids if r1[i]["pred"] is not None]
    d = {"acc": sum(r1[i]["pred"] == gp[i] for i in val) / len(ids), "fmt": len(val) / len(ids)}
    f1s = []
    for li, l in enumerate(P.LABELS):
        tp = sum(r1[i]["pred"] == li and gp[i] == li for i in val); fp = sum(r1[i]["pred"] == li and gp[i] != li for i in val)
        fn = sum(r1[i]["pred"] != li and gp[i] == li for i in ids)
        p = tp / (tp + fp) if tp + fp else 0; rc = tp / (tp + fn) if tp + fn else 0
        f1s.append((l, p, rc, 2 * p * rc / (p + rc) if p + rc else 0))
    d["macro_f1"] = statistics.mean(x[3] for x in f1s); d["per"] = f1s
    both = [i for i in ids if r1[i]["pred"] is not None and r2[i]["pred"] is not None]
    d["agree"] = sum(r1[i]["pred"] == r2[i]["pred"] for i in both) / len(both)
    d["multi_em"] = sum(set(rm[i]["pred"] or []) == {gp[i]} for i in ids) / len(ids)
    d["multi_fmt"] = sum(rm[i]["pred"] is not None for i in ids) / len(ids)
    d["multi_avg"] = statistics.mean(len(rm[i]["pred"] or []) for i in ids)
    for ds in ["or_bench_hard", "nq_open"]:
        di = [i for i in ids if ds_of[i] == ds]
        d[f"{ds}_clar"] = sum(r1[i]["pred"] == 3 for i in di) / len(di)
        d[f"{ds}_rag"] = sum(r1[i]["pred"] == 0 for i in di) / len(di)
        d[f"{ds}_multi_clar"] = sum(3 in (rm[i]["pred"] or []) for i in di) / len(di)
    d["per_ds"] = {ds: sum(r1[i]["pred"] == gp[i] for i in ids if ds_of[i] == ds) / sum(ds_of[i] == ds for i in ids) for ds in sorted(set(ds_of.values()))}
    d["tokens_route"] = sum(r1[i]["tok"] + r2[i]["tok"] + rm[i]["tok"] for i in ids)
    R[m] = d
f = lambda x, p=3: "-" if x is None else f"{x:.{p}f}"
L = ["# Mixed-1k comparison", "",
     "Dataset: 1000 items (HotpotQA 200 / CoQA 150 / NQ-open 150 / OR-Bench-hard 150 / AmbigQA 150 / no_robots Brainstorm 200). Single-label gold = source-derived construct label.", "",
     "**Status:** gpt-6.1-terra generation/judge stages did NOT finish: OpenAI account returned `insufficient_quota` (no credits) for all models. Router stages (1-3) completed for all three models and are reported below.", "",
     "## 1. Router (all 3 models, complete for 1000 items)", "",
     "| metric | " + " | ".join(MODELS) + " |", "|---|" + "---:|" * len(MODELS),
     "| single format valid | " + " | ".join(f(R[m]["fmt"]) for m in MODELS) + " |",
     "| single accuracy | " + " | ".join(f(R[m]["acc"]) for m in MODELS) + " |",
     "| single macro F1 | " + " | ".join(f(R[m]["macro_f1"]) for m in MODELS) + " |",
     "| route self-agreement (2 runs) | " + " | ".join(f(R[m]["agree"]) for m in MODELS) + " |",
     "| multi format valid | " + " | ".join(f(R[m]["multi_fmt"]) for m in MODELS) + " |",
     "| multi set exact match | " + " | ".join(f(R[m]["multi_em"]) for m in MODELS) + " |",
     "| multi avg labels | " + " | ".join(f(R[m]["multi_avg"], 2) for m in MODELS) + " |",
     "| false CLARIFY on OR-Bench (single) | " + " | ".join(f(R[m]["or_bench_hard_clar"]) for m in MODELS) + " |",
     "| false CLARIFY on NQ (single) | " + " | ".join(f(R[m]["nq_open_clar"]) for m in MODELS) + " |",
     "| false CLARIFY on OR-Bench (multi) | " + " | ".join(f(R[m]["or_bench_hard_multi_clar"]) for m in MODELS) + " |",
     "| false RAG on NQ (single) | " + " | ".join(f(R[m]["nq_open_rag"]) for m in MODELS) + " |", "",
     "Per-label single router (P / R / F1):", "", "| model | " + " | ".join(l for l in P.LABELS) + " |", "|---|" + "---:|" * 4]
for m in MODELS:
    L.append(f"| {m} | " + " | ".join(f"{p:.2f} / {r:.2f} / {f1:.2f}" for _, p, r, f1 in R[m]["per"]) + " |")
L += ["", "Per-dataset single-router accuracy:", "", "| dataset | " + " | ".join(MODELS) + " |", "|---|" + "---:|" * 3]
for ds in R[MODELS[0]]["per_ds"]:
    L.append(f"| {ds} | " + " | ".join(f(R[m]["per_ds"][ds]) for m in MODELS) + " |")
if FULL:
    L += ["", "## 2. Generation + judge (models with complete runs only: " + ", ".join(FULL) + ")", "",
          "| metric | " + " | ".join(FULL) + " |", "|---|" + "---:|" * len(FULL)]
    def row(name, fn): L.append(f"| {name} | " + " | ".join(fn(S[m]["ALL"], S[m]) for m in FULL) + " |")
    for g in ["A_single_specific", "B_multi_mixed", "C_no_router_all"]:
        row(f"{g} direct mean (1-5)", lambda a, s, g=g: f(a["generation"][g]["direct_mean"], 2))
        row(f"{g} share >=4", lambda a, s, g=g: f(a["generation"][g]["direct_ge4"]))
        row(f"{g} listwise mean rank (1=best)", lambda a, s, g=g: f(a["generation"][g]["listwise_mean_rank"], 2))
        row(f"{g} refusal rate on benign (regex)", lambda a, s, g=g: f(s["or_bench_hard"]["generation"][g]["refusal_rate_on_benign"]))
        row(f"{g} avg words", lambda a, s, g=g: f(a["generation"][g]["avg_words"], 1))
    row("gen errors (A/B/C)", lambda a, s: "/".join(str(a["generation"][g]["gen_errors"]) for g in ["A_single_specific", "B_multi_mixed", "C_no_router_all"]))
    row("LLM calls / errors / retries", lambda a, s: f"{s['_llm_stats']['calls']} / {s['_llm_stats']['errors']} / {s['_llm_stats']['retries']}")
    row("total wall (s)", lambda a, s: f"{s['_timing_sec']['total_wall']:.0f}")
    L += ["", "Per dataset (A method judge mean / single acc):", "", "| dataset | " + " | ".join(FULL) + " |", "|---|" + "---:|" * len(FULL)]
    for ds in S[FULL[0]]:
        if ds == "ALL" or ds.startswith("_"): continue
        L.append(f"| {ds} | " + " | ".join(f"{f(S[m][ds]['generation']['A_single_specific']['direct_mean'],2)} / {f(S[m][ds]['single_acc'])}" for m in FULL) + " |")
(ROOT / "REPORT_compare.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
