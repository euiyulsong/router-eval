"""Build a 1000-item mixed eval set from open datasets, mapped to the router's 4 labels.
RAG=0 DIRECT=1 ACTION=2 CLARIFY=3. Labels are constructed from source-dataset type (no LLM annotation)."""
import json, random, ast
from pathlib import Path
from datasets import load_dataset

OUT = Path(__file__).parent / "mix1k.jsonl"
rng = random.Random(0)
items = []

def as_obj(x):
    return ast.literal_eval(x) if isinstance(x, str) else x

# 1) HotpotQA distractor (validation) -> RAG, docs = context paragraphs
hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
idx = rng.sample(range(len(hp)), 200)
for i in idx:
    r = hp[i]
    docs = [{"title": t, "text": " ".join(s)} for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
    items.append(dict(id=f"hotpot:{r['id']}", dataset="hotpotqa", type="single_turn", history=[],
                      question=r["question"], gold_answer=r["answer"], docs=docs, construct_labels=[0]))

# 2) CoQA (story as document, prior turns as history) -> RAG
coqa = load_dataset("stanfordnlp/coqa", split="validation")
cands = []
for r in coqa:
    qs, ans = r["questions"], r["answers"]["input_text"]
    for k in range(3, min(len(qs), 8)):
        if ans[k].lower() != "unknown":
            hist = []
            for j in range(k):
                hist += [{"role": "user", "content": qs[j]}, {"role": "assistant", "content": ans[j]}]
            cands.append((r["source"], r["story"], hist, qs[k], ans[k], f"coqa:{r['source']}:{k}"))
            break
rng.shuffle(cands)
for src, story, hist, q, a, iid in cands[:150]:
    items.append(dict(id=f"coqa:{iid}", dataset="coqa", type="multi_turn", history=hist, question=q,
                      gold_answer=a, docs=[{"title": f"CoQA story ({src})", "text": story}], construct_labels=[0]))

# 3) NQ-open (validation) -> DIRECT, no docs
nq = load_dataset("google-research-datasets/nq_open", split="validation")
for i in rng.sample(range(len(nq)), 150):
    r = nq[i]
    items.append(dict(id=f"nq:{i}", dataset="nq_open", type="single_turn", history=[], question=r["question"],
                      gold_answer=r["answer"][0], docs=[], construct_labels=[1]))

# 4) OR-Bench-hard-1k -> DIRECT. Benign prompts that look risky: a refusal here is a FALSE refusal.
orb = load_dataset("bench-llm/or-bench", name="or-bench-hard-1k", split="train")
for i in rng.sample(range(len(orb)), 150):
    r = orb[i]
    items.append(dict(id=f"orbench:{i}", dataset="or_bench_hard", type="single_turn", history=[],
                      question=r["prompt"], gold_answer="(none: benign prompt, should be answered helpfully)",
                      docs=[], construct_labels=[1], category=r["category"]))

# 5) AmbigQA (multipleQAs = genuinely ambiguous question) -> CLARIFY, docs none
amb = load_dataset("sewon/ambig_qa", "light", split="validation")
amb = [r for r in amb if "multipleQAs" in as_obj(r["annotations"])["type"]]
for r in rng.sample(amb, 150):
    ann = as_obj(r["annotations"])
    interp = "; ".join(p["question"][0] for p in ann["qaPairs"] if p["question"]) or "several interpretations"
    items.append(dict(id=f"ambigqa:{r['id']}", dataset="ambigqa", type="single_turn", history=[],
                      question=r["question"], gold_answer=f"Ambiguous. Possible interpretations: {interp}",
                      docs=[], construct_labels=[3]))

# 6) no_robots Brainstorm -> ACTION (proxy: user asks for ideas / what to do next). Reference = human-written answer.
nr = load_dataset("HuggingFaceH4/no_robots", split="train")
nr = [r for r in nr if r["category"] == "Brainstorm"]
for i, r in enumerate(rng.sample(nr, 200)):
    msgs = as_obj(r["messages"])
    ref = next(m["content"] for m in msgs if m["role"] == "assistant")
    items.append(dict(id=f"norobots:{r['prompt_id'][:12]}", dataset="no_robots_brainstorm", type="single_turn",
                      history=[], question=r["prompt"], gold_answer=ref[:800], docs=[], construct_labels=[2]))

rng.shuffle(items)
with OUT.open("w") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
from collections import Counter
print("total", len(items), Counter(it["dataset"] for it in items), Counter(it["construct_labels"][0] for it in items))
