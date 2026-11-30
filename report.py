import json, collections, statistics
from pathlib import Path
import prompts as P
from run import RES, METHODS

def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

def single_metrics(items, rs, gold):
    rows = [(g, r) for g, r in zip(gold, rs) if g["gold_labels"] is not None]
    n = len(rows); valid = [(g, r) for g, r in rows if r["pred"] is not None]
    acc = sum(r["pred"] == g["gold_primary"] for g, r in valid) / n
    inset = sum(r["pred"] in g["gold_labels"] for g, r in valid) / n
    per = {}
    for li, l in enumerate(P.LABELS):
        tp = sum(r["pred"] == li and g["gold_primary"] == li for g, r in valid)
        fp = sum(r["pred"] == li and g["gold_primary"] != li for g, r in valid)
        fn = sum(r["pred"] != li and g["gold_primary"] == li for g, r in rows)
        per[l] = dict(zip(["precision", "recall", "f1"], f1(tp, fp, fn)))
    return {"n": n, "format_valid": len(valid) / n, "accuracy_vs_primary": acc,
            "in_gold_set_rate": inset, "macro_precision": statistics.mean(v["precision"] for v in per.values()),
            "macro_recall": statistics.mean(v["recall"] for v in per.values()),
            "macro_f1": statistics.mean(v["f1"] for v in per.values()), "per_label": per}

def multi_metrics(gold, rm):
    rows = [(g, r) for g, r in zip(gold, rm) if g["gold_labels"] is not None]
    n = len(rows); exact = 0; TP = FP = FN = 0; per = {}
    pl = {l: [0, 0, 0] for l in P.LABELS}
    for g, r in rows:
        pred = set(r["pred"] or []); gs = set(g["gold_labels"])
        exact += pred == gs
        TP += len(pred & gs); FP += len(pred - gs); FN += len(gs - pred)
        for li, l in enumerate(P.LABELS):
            pl[l][0] += (li in pred and li in gs); pl[l][1] += (li in pred and li not in gs); pl[l][2] += (li not in pred and li in gs)
    for l in P.LABELS: per[l] = dict(zip(["precision", "recall", "f1"], f1(*pl[l])))
    p, r_, f = f1(TP, FP, FN)
    return {"n": n, "format_valid": sum(r["pred"] is not None for _, r in rows) / n,
            "set_exact_match": exact / n, "micro_precision": p, "micro_recall": r_, "micro_f1": f,
            "macro_precision": statistics.mean(v["precision"] for v in per.values()),
            "macro_recall": statistics.mean(v["recall"] for v in per.values()),
            "macro_f1": statistics.mean(v["f1"] for v in per.values()), "per_label": per,
            "avg_pred_labels": statistics.mean(len(r["pred"] or []) for _, r in rows),
            "avg_gold_labels": statistics.mean(len(g["gold_labels"]) for g, _ in rows)}

def make(items, rs, rm, gens, dj, lj):
    gold = [json.loads(l) for l in (RES / "1_gold_final.jsonl").read_text().splitlines()]
    gold_by = {g["id"]: g for g in gold}
    gold_list = [gold_by[it["id"]] for it in items]
    report = {"datasets": {}}
    out = ["# Router & generation evaluation", ""]
    for ds in ["hotpotqa_100", "topiocqa_100", "aug_direct", "aug_action", "aug_clarify", "ALL"]:
        idx = [i for i, it in enumerate(items) if ds == "ALL" or it["dataset"] == ds]
        I = [items[i] for i in idx]; G = [gold_list[i] for i in idx]
        RS = [rs[i] for i in idx]; RM = [rm[i] for i in idx]
        ids = {it["id"] for it in I}
        D = [d for d in dj if d["key"].split("|")[0] in ids]
        L = [l for l in lj if l["id"] in ids]
        R = {"annotation_label_counts": dict(collections.Counter(l for g in G if g["gold_labels"] for l in g["gold_labels"])),
             "annotation_primary_counts": dict(collections.Counter(P.LABELS[g["gold_primary"]] for g in G if g["gold_primary"] is not None)),
             "annotation_failures": sum(g["gold_labels"] is None for g in G),
             "single_router": single_metrics(I, RS, G), "multi_router": multi_metrics(G, RM)}
        gen = {}
        for m in METHODS:
            sc = [d["score"] for d in D if d["method"] == m and d["score"] is not None]
            lw = [l["ranking"] for l in L if l["ranking"]]
            pos = {m2: [r.index(m2) + 1 for r in lw if m2 in r] for m2 in METHODS}
            gen[m] = {"direct_mean_score": statistics.mean(sc) if sc else None,
                      "direct_share_ge4": (sum(s >= 4 for s in sc) / len(sc)) if sc else None,
                      "direct_judge_failures": sum(1 for d in D if d["method"] == m and d["score"] is None),
                      "listwise_mean_rank": statistics.mean(pos[m]) if pos[m] else None,
                      "listwise_first_place_rate": (sum(p == 1 for p in pos[m]) / len(pos[m])) if pos[m] else None,
                      "avg_words": statistics.mean(len(g[m]["text"].split()) for g in [gens[i] for i in idx]),
                      "gen_errors": sum(bool(g[m]["err"]) for g in [gens[i] for i in idx])}
        R["generation"] = gen
        R["fallbacks"] = {"A_router_invalid": sum(gens[i]["A_fallback_used"] for i in idx),
                          "B_router_invalid_or_empty": sum(gens[i]["B_fallback_used"] for i in idx),
                          "listwise_unparsed": sum(l["ranking"] is None for l in L)}
        report["datasets"][ds] = R
        out += [f"## {ds} (n={len(I)})", "",
                "### Router labels (silver gold from LLM annotator)",
                f"- primary counts: {R['annotation_primary_counts']}; all-label counts: {R['annotation_label_counts']}; annotation failures: {R['annotation_failures']}", "",
                "### Single-label router (idx)",
                f"- format valid {R['single_router']['format_valid']:.3f}, accuracy vs primary {R['single_router']['accuracy_vs_primary']:.3f}, in gold set {R['single_router']['in_gold_set_rate']:.3f}",
                f"- macro P/R/F1 {R['single_router']['macro_precision']:.3f}/{R['single_router']['macro_recall']:.3f}/{R['single_router']['macro_f1']:.3f}", "",
                "| label | P | R | F1 |", "|---|---:|---:|---:|",
                *[f"| {l} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |" for l, v in R['single_router']['per_label'].items()], "",
                "### Multi-label router (idx list)",
                f"- format valid {R['multi_router']['format_valid']:.3f}, set EM {R['multi_router']['set_exact_match']:.3f}, avg labels pred {R['multi_router']['avg_pred_labels']:.2f} vs gold {R['multi_router']['avg_gold_labels']:.2f}",
                f"- micro P/R/F1 {R['multi_router']['micro_precision']:.3f}/{R['multi_router']['micro_recall']:.3f}/{R['multi_router']['micro_f1']:.3f}; macro P/R/F1 {R['multi_router']['macro_precision']:.3f}/{R['multi_router']['macro_recall']:.3f}/{R['multi_router']['macro_f1']:.3f}", "",
                "| label | P | R | F1 |", "|---|---:|---:|---:|",
                *[f"| {l} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |" for l, v in R['multi_router']['per_label'].items()], "",
                "### Generation (A = single-router specific, B = multi-router mixed, C = no-router all-in-one)",
                "| method | direct mean score (1-5) | share ≥4 | listwise mean rank (1=best) | 1st-place rate | avg words | judge fail | gen err |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            g = gen[m]
            f = lambda x, p=2: "-" if x is None else f"{x:.{p}f}"
            out.append(f"| {m} | {f(g['direct_mean_score'])} | {f(g['direct_share_ge4'])} | {f(g['listwise_mean_rank'])} | {f(g['listwise_first_place_rate'])} | {g['avg_words']:.1f} | {g['direct_judge_failures']} | {g['gen_errors']} |")
        out += ["", f"Fallbacks: {R['fallbacks']}", ""]
    Path(RES / "REPORT.md").write_text("\n".join(out))
    (RES / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n".join(out))
