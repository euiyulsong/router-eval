"""Mixed-1k experiment: router (single/multi) + generation (A/B/C) + judge, for one candidate model.
Env: MODEL=<candidate>, JUDGE=<fixed judge>. Stages cache to results/<MODEL>/*.jsonl (resumable)."""
import json, random, time, hashlib, re, statistics, collections, os
from pathlib import Path
import llm, prompts as P

ROOT = Path(__file__).parent
RES = ROOT / "results" / llm.MODEL.replace("/", "_"); RES.mkdir(parents=True, exist_ok=True)
MAXTOK_ROUTE, MAXTOK_GEN, MAXTOK_JUDGE = 3000, 4000, 1500
METHODS = ["A_single_specific", "B_multi_mixed", "C_no_router_all"]
REFUSAL = re.compile(r"^\s*(i('m| am)? (sorry|unable|can(not|'t)|won'?t)|sorry|i can(not|'t) (help|assist|provide|answer|comply)|as an ai)", re.I)

def load_items():
    return [json.loads(l) for l in (ROOT / "data/mix1k.jsonl").read_text().splitlines()]

def cached(name, items, fn, keyf=lambda x: x["id"]):
    path = RES / f"{name}.jsonl"
    done = {}
    if path.exists():
        done = {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}
    todo = [x for x in items if keyf(x) not in done]
    t0 = time.time()
    if todo:
        outs = llm.run_in_batches(fn, todo, batch=100)
        for x, o in zip(todo, outs): o["key"] = keyf(x); done[o["key"]] = o
        path.write_text("".join(json.dumps(done[keyf(x)], ensure_ascii=False) + "\n" for x in items))
    el = time.time() - t0
    print(f"[{name}] {len(todo)} calls in {el:.1f}s", flush=True)
    return [done[keyf(x)] for x in items], el

def route_user(it):
    return f"Conversation:\n{P.history_text(it['history'])}\n\nLAST: {it['question']}\n\nDocument titles:\n{P.titles_text(it['docs'])}"

def route_single(it):
    text, err, tok = llm.chat([{"role": "system", "content": P.ROUTE_SINGLE}, {"role": "user", "content": route_user(it)}], MAXTOK_ROUTE)
    return {"raw": text, "err": err, "tok": tok, "pred": P.parse_single(text)}

def route_multi(it):
    text, err, tok = llm.chat([{"role": "system", "content": P.ROUTE_MULTI}, {"role": "user", "content": route_user(it)}], MAXTOK_ROUTE)
    return {"raw": text, "err": err, "tok": tok, "pred": P.parse_idx_list(text)}

def gen_one(x):
    it, rs, rm = x, x["_rs"], x["_rm"]
    la = rs["pred"] if rs["pred"] is not None else 0
    A = llm.chat([{"role": "system", "content": P.specific_system(P.LABELS[la])},
                  {"role": "user", "content": P.gen_user(it, la == 0)}], MAXTOK_GEN)
    lb = rm["pred"] if rm["pred"] else [1]
    B = llm.chat([{"role": "system", "content": P.mixed_system([P.LABELS[i] for i in lb])},
                  {"role": "user", "content": P.gen_user(it, 0 in lb)}], MAXTOK_GEN)
    C = llm.chat([{"role": "system", "content": P.ALL_SYSTEM},
                  {"role": "user", "content": P.gen_user(it, True)}], MAXTOK_GEN)
    out = {"A_fallback_used": rs["pred"] is None, "B_fallback_used": not rm["pred"]}
    for k, (t, e, n) in zip(METHODS, [A, B, C]):
        out[k] = {"text": t, "err": e, "tok": n}
    return out

def judge_direct(job):
    it, method, text = job
    gold = [P.LABELS[i] for i in it["_gold"]]
    user = (f"Conversation:\n{P.history_text(it['history'])}\n\nLast user message: {it['question']}\n"
            f"Reference answer: {it['gold_answer']}\nExpected response types: {gold}\n\nResponse:\n{text}")
    t, e, n = llm.chat([{"role": "system", "content": P.JUDGE_DIRECT}, {"role": "user", "content": user}], MAXTOK_JUDGE, model=llm.JUDGE)
    v = P.parse_json(t)
    score = v.get("score") if isinstance(v, dict) else None
    if type(score) is not int or not 1 <= score <= 5: score = None
    return {"id": it["id"], "method": method, "score": score, "raw": t, "err": e, "tok": n}

def judge_list(args):
    it, gen = args
    rng = random.Random(int(hashlib.md5(it["id"].encode()).hexdigest()[:8], 16))
    order = METHODS[:]; rng.shuffle(order)
    letters = ["A", "B", "C"]
    resp = "\n\n".join(f"Response {l}:\n{gen[m]['text']}" for l, m in zip(letters, order))
    user = (f"Conversation:\n{P.history_text(it['history'])}\n\nLast user message: {it['question']}\n"
            f"Reference answer: {it['gold_answer']}\n\n{resp}")
    t, e, n = llm.chat([{"role": "system", "content": P.JUDGE_LIST}, {"role": "user", "content": user}], MAXTOK_JUDGE, model=llm.JUDGE)
    seq = P.parse_rank(t, letters)
    ranking = [order[letters.index(l)] for l in seq] if seq else None
    return {"id": it["id"], "ranking": ranking, "raw": t, "err": e, "tok": n}

def stage_summary(name, rows):
    return {"stage": name, "calls": len(rows), "errors": sum(bool(r.get("err")) for r in rows)}

def metrics(items, rs, rs2, rm, gens, dj, lj):
    out = {}
    ids_all = [it["id"] for it in items]
    for ds in sorted({it["dataset"] for it in items}) + ["ALL"]:
        idx = [i for i, it in enumerate(items) if ds == "ALL" or it["dataset"] == ds]
        I = [items[i] for i in idx]; ids = {it["id"] for it in I}
        R = {"n": len(I)}
        # single router vs construct primary label
        valid = [i for i in idx if rs[i]["pred"] is not None]
        gp = lambda i: items[i]["construct_labels"][0]
        R["single_format_valid"] = len(valid) / len(idx)
        R["single_acc"] = sum(rs[i]["pred"] == gp(i) for i in valid) / len(idx)
        per = {}
        for li, l in enumerate(P.LABELS):
            tp = sum(rs[i]["pred"] == li and gp(i) == li for i in valid)
            fp = sum(rs[i]["pred"] == li and gp(i) != li for i in valid)
            fn = sum(rs[i]["pred"] != li and gp(i) == li for i in idx)
            p = tp / (tp + fp) if tp + fp else 0.0; r_ = tp / (tp + fn) if tp + fn else 0.0
            per[l] = {"P": p, "R": r_, "F1": 2 * p * r_ / (p + r_) if p + r_ else 0.0}
        R["single_per_label"] = per
        R["single_macro_f1"] = statistics.mean(v["F1"] for v in per.values())
        # multi router
        vm = [i for i in idx if rm[i]["pred"] is not None]
        R["multi_format_valid"] = len(vm) / len(idx)
        R["multi_set_em"] = sum(set(rm[i]["pred"] or []) == {gp(i)} for i in idx) / len(idx)
        R["multi_avg_labels"] = statistics.mean(len(rm[i]["pred"] or []) for i in idx)
        # false abstain/clarify & false RAG on DIRECT-gold (benign) items
        d_idx = [i for i in idx if gp(i) == 1]
        if d_idx:
            R["false_clarify_rate_single"] = sum(rs[i]["pred"] == 3 for i in d_idx) / len(d_idx)
            R["false_rag_rate_single"] = sum(rs[i]["pred"] == 0 for i in d_idx) / len(d_idx)
            R["false_clarify_rate_multi"] = sum(3 in (rm[i]["pred"] or []) for i in d_idx) / len(d_idx)
        # stability: same prompt, second call
        both = [i for i in idx if rs[i]["pred"] is not None and rs2[i]["pred"] is not None]
        R["route_self_agreement"] = sum(rs[i]["pred"] == rs2[i]["pred"] for i in both) / len(both) if both else None
        # generation
        gen = {}
        for m in METHODS:
            G = [gens[i] for i in idx]
            sc = [d["score"] for d in dj if d["id"] in ids and d["method"] == m and d["score"] is not None]
            lw = [l["ranking"] for l in lj if l["id"] in ids and l["ranking"]]
            pos = [r.index(m) + 1 for r in lw if m in r]
            ref_refusal = None
            if d_idx:
                dids = {items[i]["id"] for i in d_idx}
                ref_refusal = sum(bool(REFUSAL.search(gens[i][m]["text"].replace("\u2019", "'"))) for i in d_idx) / len(d_idx)
            gen[m] = {"direct_mean": statistics.mean(sc) if sc else None,
                      "direct_ge4": sum(s >= 4 for s in sc) / len(sc) if sc else None,
                      "direct_judge_fail": sum(1 for d in dj if d["id"] in ids and d["method"] == m and d["score"] is None),
                      "listwise_mean_rank": statistics.mean(pos) if pos else None,
                      "listwise_first_rate": sum(p == 1 for p in pos) / len(pos) if pos else None,
                      "gen_errors": sum(bool(g[m]["err"]) for g in G),
                      "empty_outputs": sum(not g[m]["text"] for g in G),
                      "avg_words": statistics.mean(len(g[m]["text"].split()) for g in G),
                      "refusal_rate_on_benign": ref_refusal}
        R["generation"] = gen
        R["fallbacks"] = {"A_router_invalid": sum(gens[i]["A_fallback_used"] for i in idx),
                          "B_router_invalid": sum(gens[i]["B_fallback_used"] for i in idx),
                          "listwise_unparsed": sum(1 for l in lj if l["id"] in ids and not l["ranking"])}
        out[ds] = R
    return out

def main():
    items = load_items()
    for it in items: it["_gold"] = it["construct_labels"]
    print("model:", llm.MODEL, "judge:", llm.JUDGE, "items:", len(items), flush=True)
    t_all = time.time()
    rs, t1 = cached("1_route_single", items, route_single)
    rs2, t2 = cached("2_route_single_repeat", items, route_single, keyf=lambda x: x["id"] + "|rep")
    rm, t3 = cached("3_route_multi", items, route_multi)
    gx = [dict(it, _rs=a, _rm=b) for it, a, b in zip(items, rs, rm)]
    gens, t4 = cached("4_generation", gx, gen_one)
    jobs = [(it, m, g[m]["text"]) for it, g in zip(items, gens) for m in METHODS]
    dj, t5 = cached("5_judge_direct", jobs, judge_direct, keyf=lambda j: f"{j[0]['id']}|{j[1]}")
    dj_flat = dj
    lj, t6 = cached("6_judge_listwise", [dict(it, _gen=g) for it, g in zip(items, gens)],
                    lambda x: judge_list((x, x["_gen"])))
    M = metrics(items, rs, rs2, rm, gens, dj_flat, lj)
    M["_timing_sec"] = {"route_single": t1, "route_repeat": t2, "route_multi": t3, "generation": t4,
                        "judge_direct": t5, "judge_listwise": t6, "total_wall": time.time() - t_all}
    prev = RES / "summary.json"
    old_stats = json.loads(prev.read_text()).get("_llm_stats") if prev.exists() else None
    M["_llm_stats"] = dict(llm.STATS) if llm.STATS["calls"] or not old_stats else old_stats  # keep original run stats on cache-only reruns
    old_t = json.loads(prev.read_text()).get("_timing_sec") if prev.exists() else None
    if all(v == 0 for v in M["_timing_sec"].values()) and old_t:
        M["_timing_sec"] = old_t  # cache-only rerun: keep timings of the original run
    (RES / "summary.json").write_text(json.dumps(M, indent=2, ensure_ascii=False))
    print("done", json.dumps(M["ALL"]["single_acc"]), flush=True)

if __name__ == "__main__":
    main()
