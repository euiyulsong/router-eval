import os, time, random
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
MODEL = os.environ.get("MODEL", "gpt-6-luna")
JUDGE = os.environ.get("JUDGE", "gpt-6.2-sol")   # fixed judge for every candidate (no self-judging)
_client = OpenAI(max_retries=2, timeout=180)
STATS = {"calls": 0, "errors": 0, "tokens": 0, "retries": 0}

def chat(messages, max_tokens, model=None):
    """Returns (text, error_or_None, total_tokens). Retries transient failures with backoff."""
    last = None
    for attempt in range(6):
        try:
            r = _client.chat.completions.create(model=model or MODEL, messages=messages,
                                                max_completion_tokens=max_tokens)
            STATS["calls"] += 1
            text = (r.choices[0].message.content or "").strip()
            tok = r.usage.total_tokens if r.usage else 0
            STATS["tokens"] += tok
            return text, None, tok
        except Exception as e:
            last = repr(e)[:300]; STATS["retries"] += 1
            time.sleep(min(60, 2 ** attempt) + random.random())
    STATS["errors"] += 1
    return "", last, 0

def run_in_batches(fn, items, batch=100):
    """Call fn(item) concurrently, 100 requests in flight per batch."""
    out = []
    with ThreadPoolExecutor(max_workers=batch) as ex:
        for i in range(0, len(items), batch):
            out.extend(ex.map(fn, items[i:i + batch]))
    return out
