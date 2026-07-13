#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Ablation — run the pipeline as if it could NOT access the student persona.

Setting attention_min (and the parsed-but-unused grade_num) to None makes the
Stage-3 duration term a constant 0.5 for every candidate, so no persona signal
reaches ranking. We then compare the top-1 video per 初賽 question against the
frozen reference in results/初賽_檢索結果.jsonl.

Run from the repo root:
    python experiments/ablation_no_persona.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import retrieval_workflow as rw  # noqa: E402

REFERENCE = os.path.join(ROOT, "results", "初賽_檢索結果.jsonl")
OUT = os.path.join(ROOT, "results", "ablation_no_persona.json")

questions = rw.parse_questions()
for q in questions:
    q["attention_min"] = None   # persona invisible: no attention-span signal
    q["grade_num"] = None       # parsed but unused anyway

assets = [json.loads(l) for l in open(rw.CORPUS, encoding="utf-8") if l.strip()]
retriever = rw.Retriever(assets, rw.Embedder(), rw.CrossEncoder())

baseline = {json.loads(l)["id"]: json.loads(l) for l in open(REFERENCE, encoding="utf-8")}
rows = sorted([q for q in questions if q["round"] == "初賽"], key=lambda x: x["id"])

out, n_same = [], 0
for q in rows:
    best = retriever.retrieve(q)[0]
    old = baseline[q["id"]]["video"]
    same = old["url"] == best["url"]
    n_same += same
    if not same:
        print(f"[DIFF] Q{q['id']:>2} ({q['subject']}) {q['topic'][:50]}")
        print(f"        with persona: {old['title'][:70]}  ({old['duration_s']}s, "
              f"att={baseline[q['id']]['attention_min']}min)")
        print(f"        no persona  : {best['title'][:70]}  ({best['duration_s']}s)")
    out.append({"id": q["id"], "subject": q["subject"], "topic": q["topic"], "same": same,
                "with_persona": old,
                "no_persona": {"title": best["title"], "url": best["url"],
                               "duration_s": best["duration_s"], "relevance": best["relevance"],
                               "low_confidence": best["low_confidence"], "sub": best["sub"]}})

json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\n[summary] {n_same}/{len(rows)} identical top-1, {len(rows) - n_same} changed -> {OUT}")
