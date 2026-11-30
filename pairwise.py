"""Pairwise LLM judge: A (single-router specific) vs B (multi-router mixed), both orders per item."""
import json, collections, statistics as st
from pathlib import Path
import llm, prompts as P
from run import RES, METHODS

JUDGE_PAIR = """You compare two assistant responses to the same user message.
Consider correctness vs. the reference answer, helpfulness, and whether the response type fits the expected gold types.
Output ONLY one token: "1" if Response 1 is better, "2" if Response 2 is better, or "TIE" if equal. No other text."""

items = {json.loads(l)["id"]: json.loads(l) for l in (RES / "1_gold_final.jsonl").read_text().splitlines()}
data = {json.loads(l)["id"]: json.loads(l) for l in (Path(__file__).parent / "data" / "hotpotqa_100.jsonl").read_text().splitlines()}
data.update({json.loads(l)["id"]: json.loads(l) for l in (Path(__file__).parent / "data" / "topiocqa_100.jsonl").read_text().splitlines()})
data.update({json.loads(l)["id"]: json.loads(l) for l in (Path(__file__).parent / "data" / "augmented_150.jsonl").read_text().splitlines()})
gens = {json.loads(l)["id"]: json.loads(l) for l in (RES / "4_generation.jsonl").read_text().splitlines()}
gold = {i: items[i] for i in items}

jobs = []
for iid in gens:
    for order in ["AB", "BA"]:
        first, second = (gens[iid]["A_single_specific"], gens[iid]["B_multi_mixed"]) if order == "AB" else (gens[iid]["B_multi_mixed"], gens[iid]["A_single_specific"])
        jobs.append((iid, order, first["text"], second["text"]))

def judge(job):
    iid, order, r1, r2 = job
    d = data[iid]
    user = (f"Conversation:\n{P.history_text(d['history'])}\n\nLast user message: {d['question']}\n"
            f"Reference answer: {d['gold_answer']}\nExpected response types: {[P.LABELS[i] for i in gold[iid]['gold_labels']]}\n\n"
            f"Response 1:\n{r1}\n\nResponse 2:\n{r2}")
    t, e, n = llm.chat([{"role": "system", "content": JUDGE_PAIR}, {"role": "user", "content": user}], 1500)
    return {"id": iid, "order": order, "raw": t, "err": e, "tok": n}

outs = llm.run_in_batches(judge, jobs, batch=100)
(RES / "7_pairwise_AB.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outs))

# Map each call back to a winner: order AB → "1"=A, "2"=B; order BA → "1"=B, "2"=A.
verdict = {}
for o in outs:
    t = o["raw"].strip().upper()
    if t not in ("1", "2", "TIE"):
        verdict.setdefault(o["id"], {})[o["order"]] = "INVALID"; continue
    if t == "TIE": w = "TIE"
    elif o["order"] == "AB": w = "A" if t == "1" else "B"
    else: w = "B" if t == "1" else "A"
    verdict.setdefault(o["id"], {})[o["order"]] = w

final = collections.Counter()
for iid, v in verdict.items():
    ab, ba = v.get("AB"), v.get("BA")
    if ab == ba and ab in ("A", "B"): final[ab] += 1
    elif ab == "TIE" and ba == "TIE": final["TIE"] += 1
    elif "INVALID" in (ab, ba): final["INVALID"] += 1
    else: final["INCONSISTENT(position-biased)"] += 1
print("per-item result (both orders must agree):", dict(final))
single = collections.Counter(w for v in verdict.values() for w in v.values())
print("per-call:", dict(single), "| errors:", sum(bool(o["err"]) for o in outs))
