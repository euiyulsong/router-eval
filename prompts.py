import json, re
LABELS = ["RAG", "DIRECT", "ACTION", "CLARIFY"]
LABEL_DEF = {
 "RAG": "The answer requires the provided documents (retrieved evidence).",
 "DIRECT": "The question can be answered now from general knowledge; no documents are needed.",
 "ACTION": "The user wants a recommended next step, plan, or what to do/try next.",
 "CLARIFY": "The request is ambiguous or missing information (e.g., unresolved reference), so a clarifying question or abstention is best.",
}
LABEL_TEXT = "\n".join(f"{i}. {l}: {LABEL_DEF[l]}" for i, l in enumerate(LABELS))

def history_text(h):
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in h) or "(no prior turns)"

def titles_text(docs):
    return "\n".join(f"- [{i}] {d['title']}" for i, d in enumerate(docs))

def docs_text(docs):
    return "\n\n".join(f"[{i}] {d['title']}\n{d['text']}" for i, d in enumerate(docs))

# ---- gold (silver) annotation: LLM annotator with rubric, sees history + question + titles
ANNOTATE = f"""You label how an assistant should respond to the user's LAST message.
Possible response types (index: meaning):
{LABEL_TEXT}
Multiple types may apply. Output JSON only: {{"labels": [indices sorted ascending], "primary": index}}
"primary" is the single most important type."""

# ---- routers
ROUTE_SINGLE = f"""Choose the single best response type for the user's LAST message.
Response types (index: meaning):
{LABEL_TEXT}
Output only the index as a single integer (0-3). No other text."""

ROUTE_MULTI = f"""Choose ALL response types needed for the user's LAST message.
Response types (index: meaning):
{LABEL_TEXT}
Output only a JSON list of integer indices, sorted ascending, e.g. [0,2]. Must be non-empty. No other text."""

# ---- specific per-function prompts (approach A)
FUNC_INSTR = {
 "RAG": "Answer the last user message using ONLY the provided documents, in the conversation context. Resolve references from history. Be concise (1-3 sentences). If the documents do not contain the answer, say so briefly.",
 "DIRECT": "Answer the last user message directly from general knowledge. Be concise: at most 2 sentences. Do not mention documents.",
 "ACTION": "Recommend the most useful next step for the user. Be concise: at most 3 short sentences or bullets.",
 "CLARIFY": "The request is ambiguous or underspecified. Ask ONE specific clarifying question (or say what information is missing). Be concise: at most 2 sentences.",
}
def specific_system(label):
    return f"You are a helpful assistant. {FUNC_INSTR[label]}"

# ---- mixed prompt built from a predicted label set (approach B)
def mixed_system(labels):
    parts = [f"- {l}: {FUNC_INSTR[l]}" for l in labels]
    return ("You are a helpful assistant. The following response functions were selected for this turn. "
            "Combine them into ONE response, following each function's instruction below:\n" + "\n".join(parts) +
            "\nKeep the whole response concise. If RAG is not selected, do not use or mention documents.")

# ---- single prompt covering all four functions, no router (approach C)
ALL_SYSTEM = ("You are a helpful assistant. For the user's last message, decide yourself which of these response functions fit, "
  "and produce one response accordingly:\n" +
  "\n".join(f"- {l}: {FUNC_INSTR[l]}" for l in LABELS) +
  "\nUse the provided documents only if the RAG function fits. When you do not use documents, keep the response brief. "
  "Output only the final response to the user.")

def gen_user(item, with_docs):
    s = f"Conversation history:\n{history_text(item['history'])}\n\nLast user message: {item['question']}"
    if with_docs:
        s += f"\n\nDocuments:\n{docs_text(item['docs'])}"
    return s

# ---- judges
JUDGE_DIRECT = """You evaluate an assistant response to the user's last message.
Given: conversation, last user message, reference answer, and the expected response types (gold).
Score 1-5: 5 = correct, grounded in the reference where relevant, and the response type fits the gold types; 3 = partially right or wrong type but reasonable; 1 = wrong or unhelpful.
Output JSON only: {"score": <int 1-5>}"""

JUDGE_LIST = """You rank several assistant responses to the same user message, best to worst.
Consider correctness vs. the reference answer and whether the response type fits the expected gold types.
Output ONLY the ranking of the response letters, e.g. "B > C > A". No other text."""

def parse_json(text):
    m = re.search(r"\{.*\}|\[.*\]", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except (ValueError, AttributeError):
        return None

def parse_idx_list(text):
    v = parse_json(text)
    if isinstance(v, dict): v = v.get("labels")
    if not isinstance(v, list) or not v or any(type(x) is not int or not 0 <= x < 4 for x in v):
        return None
    if len(set(v)) != len(v): return None
    return sorted(v)

def parse_single(text):
    m = re.fullmatch(r"\s*(\d)\s*", text)
    return int(m.group(1)) if m and int(m.group(1)) < 4 else None

def parse_rank(text, letters):
    found = re.findall(r"[A-C]", text)
    seq = []
    for c in found:
        if c in letters and c not in seq: seq.append(c)
    return seq if sorted(seq) == sorted(letters) else None
