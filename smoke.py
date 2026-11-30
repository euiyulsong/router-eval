import json, llm, prompts as P
items=[json.loads(l) for l in open('data/topiocqa_100.jsonl')][:2]
for it in items:
    t,e,n=llm.chat([{"role":"system","content":P.ANNOTATE},{"role":"user","content":P.history_text(it['history'])+"\nLAST: "+it['question']+"\nDocs:\n"+P.titles_text(it['docs'])}],2000)
    print('annot:',repr(t),e,n)
    t,e,n=llm.chat([{"role":"system","content":P.ALL_SYSTEM},{"role":"user","content":P.gen_user(it,True)}],2000)
    print('gen:',repr(t[:200]),e,n)
