import json, urllib.request
from pathlib import Path
OUT = Path(__file__).parent
SRC = Path(__file__).parent.parent / "multiturn-rag-selection-compare/data/data_topiocqa_rag100.jsonl"

# 1) HotpotQA (distractor, validation) - first 100 rows via HF datasets-server
url = ("https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
       "&config=distractor&split=validation&offset=0&length=100")
rows = json.load(urllib.request.urlopen(url, timeout=120))["rows"]
with open(OUT / "hotpotqa_100.jsonl", "w") as f:
    for r in rows:
        r = r["row"]
        docs = [{"title": t, "text": " ".join(s)} for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
        f.write(json.dumps({"id": r["id"], "source": "hotpotqa/hotpot_qa:distractor:validation",
                            "type": "single_turn", "history": [], "question": r["question"],
                            "gold_answer": r["answer"], "docs": docs,
                            "gold_titles": sorted(set(r["supporting_facts"]["title"]))},
                           ensure_ascii=False) + "\n")

# 2) TopiOCQA multi-turn RAG (from euiyulsong/multiturn-rag-selection-compare)
n = 0
with open(OUT / "topiocqa_100.jsonl", "w") as f:
    for line in SRC.read_text().splitlines():
        r = json.loads(line); n += 1
        f.write(json.dumps({"id": r["id"], "source": "nvidia/ChatRAG-Bench data/topiocqa/dev.json",
                            "type": "multi_turn", "history": r["history"], "question": r["last_user"],
                            "gold_answer": r.get("answer"), "docs": r["candidates"],
                            "gold_titles": None, "_extra_keys": sorted(r.keys())},
                           ensure_ascii=False) + "\n")
print("hotpot", len(rows), "topiocqa", n)
