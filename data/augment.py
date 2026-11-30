"""Augment with known-target labels: DIRECT (TriviaQA no-context + unrelated docs),
ACTION and CLARIFY (rewrite last turn of TopiOCQA conversations)."""
import json, random, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "router_eval"))
import llm, prompts as P
from concurrent.futures import ThreadPoolExecutor

D = Path(__file__).parent
rng = random.Random(7)
hotpot = [json.loads(l) for l in (D / "hotpotqa_100.jsonl").read_text().splitlines()]
topic = [json.loads(l) for l in (D / "topiocqa_100.jsonl").read_text().splitlines()]

# ---- DIRECT: TriviaQA no-context; docs are unrelated (from HotpotQA) so they are not needed
url = ("https://datasets-server.huggingface.co/rows?dataset=mandarjoshi/trivia_qa"
       "&config=rc.nocontext&split=validation&offset=0&length=50")
trivia = json.load(urllib.request.urlopen(url, timeout=120))["rows"]
distract_pool = [d for h in hotpot for d in h["docs"]]
direct = []
for i, r in enumerate(trivia):
    r = r["row"]
    direct.append({"id": f"aug_direct:{r['question_id']}", "source": "mandarjoshi/trivia_qa:rc.nocontext:validation",
        "dataset": "aug_direct", "type": "single_turn", "history": [], "question": r["question"],
        "gold_answer": r["answer"]["value"], "docs": rng.sample(distract_pool, 10), "gold_titles": [],
        "construct_labels": [1]})

# ---- ACTION / CLARIFY: rewrite the last user turn of TopiOCQA conversations
REWRITE = {
 "ACTION": ("Write a NEW last user message for this conversation. The user asks what they should do next, "
            "which step or plan to take, or for a recommendation based on the conversation. Keep it natural and short. "
            "Do not answer it. Output JSON only: {\"message\": \"...\"}"),
 "CLARIFY": ("Write a NEW last user message for this conversation that is AMBIGUOUS: it refers to something with an "
             "unresolvable reference (e.g. 'that one', 'the other thing', 'it') or omits the key information needed to answer. "
             "It must not be answerable without asking the user a follow-up question. Short and natural. "
             "Output JSON only: {\"message\": \"...\"}"),
}
def make(args):
    label, it = args
    conv = P.history_text(it["history"])
    text, err, _ = llm.chat([{"role": "system", "content": REWRITE[label]},
        {"role": "user", "content": f"Conversation:\n{conv}\n\nPrevious last user message: {it['question']}"}], 2000)
    v = P.parse_json(text)
    msg = v.get("message", "").strip() if isinstance(v, dict) else ""
    if not msg or msg == it["question"]: return None
    return dict(it, id=f"aug_{label.lower()}:{it['id']}", dataset=f"aug_{label.lower()}",
                source=it["source"] + " (rewritten last turn)", question=msg, gold_answer=(
                    "(no fixed answer: expected " + ("a recommended next step" if label == "ACTION" else "a clarifying question") + ")"),
                gold_titles=[], construct_labels=[P.LABELS.index(label)])

seeds_action = topic[:50]; seeds_clar = topic[50:100]
with ThreadPoolExecutor(100) as ex:
    rows_a = list(ex.map(make, [("ACTION", x) for x in seeds_action]))
    rows_c = list(ex.map(make, [("CLARIFY", x) for x in seeds_clar]))
action = [x for x in rows_a if x]; clar = [x for x in rows_c if x]
print("counts", len(direct), len(action), len(clar), "failed rewrites", 100 - len(action) - len(clar))

# DIRECT gold: TriviaQA answer; construct label = DIRECT
out = direct + action + clar
(D / "augmented_150.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
print("wrote", len(out), "->", D / "augmented_150.jsonl")
