import os, time
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
MODEL = os.environ.get("MODEL", "gpt-6-luna")
_client = OpenAI(max_retries=3, timeout=180)

def chat(messages, max_tokens):
    """Returns (text, error_or_None, total_tokens)."""
    last = None
    for attempt in range(4):
        try:
            r = _client.chat.completions.create(model=MODEL, messages=messages,
                                                max_completion_tokens=max_tokens)
            text = (r.choices[0].message.content or "").strip()
            return text, None, (r.usage.total_tokens if r.usage else 0)
        except Exception as e:  # retry transient failures
            last = repr(e); time.sleep(2 ** attempt)
    return "", last, 0

def run_in_batches(fn, items, batch=100):
    """Call fn(item) concurrently, 100 requests in flight per batch."""
    out = []
    with ThreadPoolExecutor(max_workers=batch) as ex:
        for i in range(0, len(items), batch):
            out.extend(ex.map(fn, items[i:i + batch]))
    return out
