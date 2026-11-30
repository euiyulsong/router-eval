"""Router + generation + evaluation pipeline. Stages cache to results/*.jsonl (resumable)."""
import json, random, time, collections, hashlib
from pathlib import Path
import llm, prompts as P

ROOT = Path(__file__).parent
import os
RES = ROOT / os.environ.get("RES_DIR", "results"); RES.mkdir(exist_ok=True)
DATA = ROOT / "data"
MAXTOK_ROUTE, MAXTOK_GEN, MAXTOK_JUDGE = 3000, 4000, 1500
METHODS = ["A_single_specific", "B_multi_mixed", "C_no_router_all"]

def load_items():
    items = []
    for name in ["hotpotqa_100", "topiocqa_100", "augmented_150"]:
        for l in (DATA / f"{name}.jsonl").read_text().splitlines():
            r = json.loads(l)
            r.setdefault("dataset", name); items.append(r)
    return items

def cached(name, items, fn):
    path = RES / f"{name}.jsonl"
    done = {}
    if path.exists():
        done = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
    todo = [it for it in items if it["id"] not in done]
    t0 = time.time()
    if todo:
        outs = llm.run_in_batches(fn, todo, batch=100)
        for it, o in zip(todo, outs): o["id"] = it["id"]; done[it["id"]] = o
        path.write_text("".join(json.dumps(done[it["id"]], ensure_ascii=False) + "\n" for it in items))
    print(f"[{name}] {len(todo)} calls in {time.time()-t0:.1f}s")
    return [done[it["id"]] for it in items]

# ---- stage 1: gold labels (silver, LLM annotator)
def annotate(it):
    text, err, tok = llm.chat([{"role": "system", "content": P.ANNOTATE},
        {"role": "user", "content": f"Conversation:\n{P.history_text(it['history'])}\n\nLAST: {it['question']}\n\nDocument titles:\n{P.titles_text(it['docs'])}"}], MAXTOK_ROUTE)
    v = P.parse_json(text)
    ok = isinstance(v, dict) and P.parse_idx_list(json.dumps(v.get("labels"))) is not None and v.get("primary") in v.get("labels", [])
    return {"raw": text, "err": err, "tok": tok, "gold_labels": sorted(v["labels"]) if ok else None,
            "gold_primary": v["primary"] if ok else None}

# ---- stage 2: routers
def route_user(it):
    return f"Conversation:\n{P.history_text(it['history'])}\n\nLAST: {it['question']}\n\nDocument titles:\n{P.titles_text(it['docs'])}"

def route_single(it):
    text, err, tok = llm.chat([{"role": "system", "content": P.ROUTE_SINGLE}, {"role": "user", "content": route_user(it)}], MAXTOK_ROUTE)
    return {"raw": text, "err": err, "tok": tok, "pred": P.parse_single(text)}

def route_multi(it):
    text, err, tok = llm.chat([{"role": "system", "content": P.ROUTE_MULTI}, {"role": "user", "content": route_user(it)}], MAXTOK_ROUTE)
    return {"raw": text, "err": err, "tok": tok, "pred": P.parse_idx_list(text)}

# ---- stage 3: generation under three approaches
def gen_one(x):
    it, rs, rm = x, x["_rs"], x["_rm"]
    # A: single-label router -> specific prompt (fallback RAG if invalid)
    la = rs["pred"] if rs["pred"] is not None else 0
    A = llm.chat([{"role": "system", "content": P.specific_system(P.LABELS[la])},
                  {"role": "user", "content": P.gen_user(it, la == 0)}], MAXTOK_GEN)
    # B: multi-label router -> mixed prompt (fallback DIRECT if invalid/empty)
    lb = rm["pred"] if rm["pred"] else [1]
    B = llm.chat([{"role": "system", "content": P.mixed_system([P.LABELS[i] for i in lb])},
                  {"role": "user", "content": P.gen_user(it, 0 in lb)}], MAXTOK_GEN)
    # C: no router, one prompt covering all four functions; docs always visible
    C = llm.chat([{"role": "system", "content": P.ALL_SYSTEM},
                  {"role": "user", "content": P.gen_user(it, True)}], MAXTOK_GEN)
    out = {"A_fallback_used": rs["pred"] is None, "B_fallback_used": not rm["pred"]}
    for k, (t, e, n) in zip(METHODS, [A, B, C]):
        out[k] = {"text": t, "err": e, "tok": n}
    return out

# ---- stage 4a: direct assessment
def judge_direct(job):
    it, method, text = job
    gold = {"labels": [P.LABELS[i] for i in (it.get("_gold") or [])]}
    user = (f"Conversation:\n{P.history_text(it['history'])}\n\nLast user message: {it['question']}\n"
            f"Reference answer: {it['gold_answer']}\nExpected response types: {gold['labels']}\n\nResponse:\n{text}")
    t, e, n = llm.chat([{"role": "system", "content": P.JUDGE_DIRECT}, {"role": "user", "content": user}], MAXTOK_JUDGE)
    v = P.parse_json(t)
    score = v.get("score") if isinstance(v, dict) else None
    if type(score) is not int or not 1 <= score <= 5: score = None
    return {"id": it["id"], "method": method, "score": score, "raw": t, "err": e, "tok": n}

# ---- stage 4b: listwise ranking (randomized letter order per item)
def judge_list(args):
    it, gen = args
    rng = random.Random(int(hashlib.md5(it["id"].encode()).hexdigest()[:8], 16))
    order = METHODS[:]; rng.shuffle(order)
    letters = ["A", "B", "C"]
    resp = "\n\n".join(f"Response {l}:\n{gen[m]['text']}" for l, m in zip(letters, order))
    user = (f"Conversation:\n{P.history_text(it['history'])}\n\nLast user message: {it['question']}\n"
            f"Reference answer: {it['gold_answer']}\n\n{resp}")
    t, e, n = llm.chat([{"role": "system", "content": P.JUDGE_LIST}, {"role": "user", "content": user}], MAXTOK_JUDGE)
    seq = P.parse_rank(t, letters)
    ranking = [order[letters.index(l)] for l in seq] if seq else None
    return {"id": it["id"], "ranking": ranking, "letter_order": dict(zip(letters, order)), "raw": t, "err": e, "tok": n}

def main():
    items = load_items()
    print("items:", len(items))
    gold = cached("1_gold", items, annotate)
    # Gold: construct label where available (augmented items), else LLM annotator (silver).
    final = []
    for it, g in zip(items, gold):
        if it.get("construct_labels") is not None:
            g = dict(g, annotator_labels=g["gold_labels"], gold_labels=it["construct_labels"],
                     gold_primary=it["construct_labels"][0], gold_source="construct")
        else:
            g = dict(g, gold_source="annotator")
        it["_gold"] = g["gold_labels"]; final.append(g)
    (RES / "1_gold_final.jsonl").write_text("".join(json.dumps(dict(g, id=it["id"]), ensure_ascii=False) + "\n" for it, g in zip(items, final)))
    agree = [(g["annotator_labels"] == g["gold_labels"]) for g in final if "annotator_labels" in g and g["annotator_labels"] is not None]
    print(f"annotator vs construct exact-set agreement on augmented: {sum(agree)}/{len(agree)}")
    rs = cached("2_route_single", items, route_single)
    rm = cached("3_route_multi", items, route_multi)
    gen_items = [dict(it, _rs=a, _rm=b) for it, a, b in zip(items, rs, rm)]
    gens = cached("4_generation", gen_items, gen_one)
    jobs = [(it, m, g[m]["text"]) for it, g in zip(items, gens) for m in METHODS]
    dj = cached_jobs("5_direct", jobs, judge_direct, lambda j: f"{j[0]['id']}|{j[1]}")
    lj = cached("6_listwise", [dict(it, _gen=g) for it, g in zip(items, gens)],
                lambda x: judge_list((x, x["_gen"])))
    import report; report.make(items, rs, rm, gens, dj, lj)

def cached_jobs(name, jobs, fn, keyf):
    path = RES / f"{name}.jsonl"
    done = {}
    if path.exists():
        done = {r["key"]: r for r in map(json.loads, path.read_text().splitlines())}
    todo = [j for j in jobs if keyf(j) not in done]
    t0 = time.time()
    if todo:
        outs = llm.run_in_batches(fn, todo, batch=100)
        for j, o in zip(todo, outs): o["key"] = keyf(j); done[o["key"]] = o
        path.write_text("".join(json.dumps(done[keyf(j)], ensure_ascii=False) + "\n" for j in jobs))
    print(f"[{name}] {len(todo)} calls in {time.time()-t0:.1f}s")
    return [done[keyf(j)] for j in jobs]

if __name__ == "__main__":
    main()
