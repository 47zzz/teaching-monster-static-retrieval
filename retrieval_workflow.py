#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Static Asset Retrieval Workflow  (Teaching Monster — Organizer Baseline #3)
===========================================================================

A NON-GENERATIVE, **LLM-FREE** baseline: for each teaching task it retrieves the
single best pre-existing, Creative-Commons-licensed, human-taught video.

Self-contained, deterministic, reproducible. The whole pipeline is here:

    parse questions  ->  (harvest CC videos)  ->  embed  ->  retrieve + re-rank
    -> write one result file (each 初賽 question + its found video URL + raw input)

No large language model is used anywhere: matching is dense sentence-embedding
similarity (bge) plus a light, transparent pedagogical re-rank (subject / grade /
duration / knowledge-point coverage).

Run (uses the frozen corpus, no network, ~seconds on GPU):
    PY=/home/zzz9447/miniconda3/envs/TM/bin/python
    $PY retrieval_workflow.py                 # -> 初賽_檢索結果.md
    $PY retrieval_workflow.py --round all      # all 64 questions
    $PY retrieval_workflow.py --harvest        # (optional) rebuild corpus from the web

Inputs : 題目轉換結果.txt (raw competition input), corpus/assets.jsonl (frozen pool)
Output : 初賽_檢索結果.md
"""
import os
import re
import csv
import json
import argparse

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_TXT = os.path.join(ROOT, "題目轉換結果.txt")
CORPUS = os.path.join(ROOT, "corpus", "assets.jsonl")

# --------------------------------------------------------------------------- #
# Configuration (inlined — no external config file)
# --------------------------------------------------------------------------- #
# Stage 1 — dense bi-encoder (RECALL): pull a generous candidate set.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
DEVICE = "cuda"
MAX_TOKENS = 512
CHUNK_WORDS, CHUNK_OVERLAP = 180, 40
DENSE_TOP_N = 100         # candidates handed to the cross-encoder (wide recall)
DENSE_DOC_W, DENSE_CHUNK_W = 0.65, 0.35

# Stage 2 — cross-encoder reranker (PRECISION): the literature-backed fix for the
# "keyword-density / aboutness-vs-relevance" bias. Joint query-document attention
# scores actual relevance, not term overlap (Nogueira & Cho 2019; SBERT retrieve-
# rerank; Glockner et al. 2025). A small relevance model — NOT a generative LLM.
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"   # English, ~80MB, fast
# (heavier multilingual alternative: "BAAI/bge-reranker-v2-m3")
REL_THRESHOLD_LOGIT = 0.0     # sigmoid(0)=0.5; below this => flag low-confidence / likely corpus gap

# Stage 3 — minimal, OBJECTIVE tie-breakers only (no hand-tuned keyword/grade heuristics).
TOP_K = 1
OFF_SUBJECT_PENALTY = 3.0     # logit units subtracted if the video's subject != query subject
DURATION_PENALTY_SCALE = 2.0  # logit units lost when a video badly overshoots attention span
DUR_IDEAL_LOW, DUR_IDEAL_HIGH, DUR_HARD_HIGH = 0.4, 1.5, 3.0

# --------------------------------------------------------------------------- #
# Subjects / grades / text helpers
# --------------------------------------------------------------------------- #
SUBJECT_ZH2EN = {"物理": "Physics", "生物": "Biology",
                 "數學": "Mathematics", "資訊": "Computer Science"}
SUBJECT_ALIASES = {
    "Physics": {"physics", "mechanics", "optics", "thermodynamics", "quantum"},
    "Biology": {"biology", "life science", "genetics", "ecology", "physiology",
                "anatomy", "neuroscience"},
    "Mathematics": {"math", "maths", "mathematics", "calculus", "algebra",
                    "geometry", "statistics", "trigonometry", "probability"},
    "Computer Science": {"computer science", "cs", "information", "informatics",
                         "data science", "machine learning", "ml", "programming",
                         "artificial intelligence", "ai", "deep learning"},
}
_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
        "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
        "twelfth": 12}
_STOP = set("a an the of to in on for and or is are be as that this with by from it "
            "its their they how why what when where which can will would using use "
            "used between within into about not but also each both than then students "
            "student will able understand apply analyze evaluate remember create "
            "describe explain identify".split())


def canon_subject(s):
    if not s:
        return ""
    s = s.strip()
    if s in SUBJECT_ZH2EN:
        return SUBJECT_ZH2EN[s]
    sl = s.lower()
    for en, al in SUBJECT_ALIASES.items():
        if sl == en.lower() or sl in al or en.lower() in sl or any(a in sl for a in al):
            return en
    return s


def subject_signals(text):
    sl = (text or "").lower()
    return {en for en, al in SUBJECT_ALIASES.items()
            if en.lower() in sl or any(a in sl for a in al)}


def parse_grade(t):
    if not t:
        return None
    t = t.lower()
    m = re.search(r'(\d+)\s*(?:st|nd|rd|th)?[\s-]*year\s+(?:univ|undergrad|college)', t)
    if m:
        return 12 + int(m.group(1))
    if re.search(r'universit|undergrad|college', t):
        m2 = re.search(r'(\d+)\s*(?:st|nd|rd|th)?[\s-]*year', t)
        return 12 + (int(m2.group(1)) if m2 else 1)
    for pat in (r'grade\s*(\d{1,2})', r'(\d{1,2})\s*(?:st|nd|rd|th)\s*grade'):
        n = [int(x) for x in re.findall(pat, t)]
        if n:
            return round(sum(n) / len(n))
    for w, n in _ORD.items():
        if re.search(rf'\b{w}\b', t):
            return n
    m = re.search(r'\b(\d{1,2})\b', t)
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= 12 else None


def parse_minutes(t):
    m = re.search(r'(\d+)\s*min', (t or "").lower())
    return int(m.group(1)) if m else None


def content_tokens(t):
    return [w for w in re.findall(r"[a-z0-9]+", (t or "").lower())
            if w not in _STOP and len(w) > 2]


def split_labeled(text, labels):
    pos = sorted((m.start(), m.end(), lab) for lab in labels
                 for m in [re.search(re.escape(lab), text)] if m)
    out = {}
    for i, (st, en, lab) in enumerate(pos):
        nxt = pos[i + 1][0] if i + 1 < len(pos) else len(text)
        out[lab.rstrip(':').strip()] = text[en:nxt].strip().strip(';').strip()
    return out


def split_points(text):
    if not text:
        return []
    if re.search(r'(^|\s)\d+[.)]\s', text):
        parts = re.split(r'(?:^|\s)\d+[.)]\s+', text)
    else:
        parts = re.split(r'(?<=[.;])\s+', text)
    return [p.strip(" .;\n\t") for p in parts if len(p.strip(" .;\n\t")) >= 8]


# --------------------------------------------------------------------------- #
# 1) parse the competition input  ->  structured questions (+ verbatim raw block)
# --------------------------------------------------------------------------- #
HEADER = re.compile(r'^###\s*第\s*(\d+)\s*題\s*\[([^\]]+)\]')
CR_LABELS = ["Big Idea:", "Big Concept:", "Topic:", "Bloom's Cognitive Levels:",
             "Bloom's Taxonomy:", "Learning Objectives:", "Learning Goal:",
             "Key Knowledge Points:", "Key Learning Points:"]
PER_LABELS = ["Grade:", "Attention Span:", "Focus Time:", "Background Knowledge:"]


def parse_questions():
    lines = open(QUESTIONS_TXT, encoding="utf-8").read().splitlines()
    recs, cur, raw = [], None, []
    for ln in lines:
        h = HEADER.match(ln)
        if h:
            if cur:
                cur["raw_block"] = "\n".join(raw).strip()
                recs.append(cur)
            raw = [ln]
            tag = [x.strip() for x in h.group(2).split("|")]
            cur = {"id": int(h.group(1)),
                   "subject": canon_subject(tag[0] if tag else ""),
                   "round": tag[1] if len(tag) > 1 else "",
                   "instructor": tag[2] if len(tag) > 2 else "",
                   "group": tag[3] if len(tag) > 3 else "",
                   "qnum": tag[4] if len(tag) > 4 else "", "_cr": "", "_per": ""}
            continue
        if cur is None:
            continue
        raw.append(ln)
        s = ln.strip()
        if s.lower().startswith("course requirement:"):
            cur["_cr"] = s.split(":", 1)[1].strip()
        elif s.lower().startswith("student persona:"):
            cur["_per"] = s.split(":", 1)[1].strip()
    if cur:
        cur["raw_block"] = "\n".join(raw).strip()
        recs.append(cur)

    for r in recs:
        r["course_requirement"] = r["_cr"]   # verbatim raw input, split in two
        r["student_persona"] = r["_per"]
        cr = split_labeled(r.pop("_cr"), CR_LABELS)
        per = split_labeled(r.pop("_per"), PER_LABELS)
        r["big_idea"] = cr.get("Big Idea") or cr.get("Big Concept", "")
        r["topic"] = cr.get("Topic", "")
        r["learning_objectives"] = cr.get("Learning Objectives") or cr.get("Learning Goal", "")
        kp_raw = cr.get("Key Knowledge Points") or cr.get("Key Learning Points", "")
        r["key_points"] = split_points(kp_raw)
        r["grade_num"] = parse_grade(per.get("Grade", ""))
        r["attention_min"] = parse_minutes(per.get("Attention Span") or per.get("Focus Time", ""))
        # course-requirement-centric query text (persona is NOT used for matching)
        r["query_text"] = " ".join(p for p in [
            f"Subject: {r['subject']}.",
            f"Big idea: {r['big_idea']}." if r["big_idea"] else "",
            f"Topic: {r['topic']}." if r["topic"] else "",
            f"Learning objectives: {r['learning_objectives']}" if r["learning_objectives"] else "",
            f"Key knowledge points: {kp_raw}" if kp_raw else "",
        ] if p)
    return recs


# --------------------------------------------------------------------------- #
# 2) embedding model (bge via transformers — no extra installs, GPU)
# --------------------------------------------------------------------------- #
class Embedder:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
        self.model = AutoModel.from_pretrained(EMBED_MODEL)
        self.device = DEVICE if (DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model.to(self.device).eval()

    def encode(self, texts, is_query=False, bs=64):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.model.config.hidden_size), dtype="float32")
        texts = [(QUERY_INSTRUCTION + t if is_query else t) or " " for t in texts]
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                enc = self.tok(texts[i:i + bs], padding=True, truncation=True,
                               max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
                v = self.model(**enc).last_hidden_state[:, 0]          # CLS pooling (bge)
                v = self.torch.nn.functional.normalize(v, p=2, dim=1)
                out.append(v.cpu().numpy().astype("float32"))
        return np.vstack(out)


def chunk(text):
    w = (text or "").split()
    if not w:
        return []
    step, out, i = max(1, CHUNK_WORDS - CHUNK_OVERLAP), [], 0
    while i < len(w):
        out.append(" ".join(w[i:i + CHUNK_WORDS]))
        if i + CHUNK_WORDS >= len(w):
            break
        i += step
    return out


def asset_doc_text(a):
    bits = [a.get("title", "")]
    if a.get("channel"):
        bits.append(f"by {a['channel']}")
    if a.get("categories"):
        bits.append("category: " + ", ".join(a["categories"]))
    if a.get("tags"):
        bits.append("tags: " + ", ".join(a["tags"][:12]))
    if a.get("description"):
        bits.append(a["description"][:1000])
    return ". ".join(b for b in bits if b)


# --------------------------------------------------------------------------- #
# 3) structured re-rank signals (all in ~[0,1]; transparent, no LLM)
# --------------------------------------------------------------------------- #
def duration_fit(dur_s, att_min):
    """Objective attention-span fit in [0,1]. The only persona signal kept —
    no keyword/grade heuristics (those were a bias source and are removed)."""
    if not dur_s or not att_min:
        return 0.5
    r = (dur_s / 60.0) / att_min
    if r <= DUR_IDEAL_HIGH:
        return 1.0 if r >= DUR_IDEAL_LOW else 0.5 + 0.5 * r / DUR_IDEAL_LOW
    return max(0.0, 1.0 - (r - DUR_IDEAL_HIGH) / (DUR_HARD_HIGH - DUR_IDEAL_HIGH))


def _sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-x)))


class CrossEncoder:
    """Stage-2 cross-encoder reranker: scores (query, passage) JOINTLY.

    A small sequence-classification transformer (NOT a generative LLM), loaded
    with the same raw-transformers pattern as the bi-encoder (no new install).
    Because every query token attends to every passage token, a passage that
    merely repeats topic keywords without teaching does not score as relevant —
    the literature-backed fix for the keyword-density / aboutness-vs-relevance
    bias (Nogueira & Cho 2019; SBERT retrieve-rerank; Glockner et al. 2025).
    """
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(RERANK_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL)
        self.device = DEVICE if (DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model.to(self.device).eval()

    def scores(self, query, passages, bs=32):
        """One raw relevance logit per passage (higher = more relevant)."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(passages), bs):
                p = passages[i:i + bs]
                enc = self.tok([query] * len(p), p, padding=True, truncation=True,
                               max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
                out.extend(self.model(**enc).logits.squeeze(-1).detach().cpu().tolist())
        return out


# --------------------------------------------------------------------------- #
# 4) retriever
# --------------------------------------------------------------------------- #
class Retriever:
    def __init__(self, assets, emb, reranker):
        self.assets, self.emb, self.reranker = assets, emb, reranker
        self.doc_embs = emb.encode([asset_doc_text(a) for a in assets])
        chunks, owners = [], []
        for idx, a in enumerate(assets):
            cs = chunk(a.get("transcript", "")) or chunk(a.get("description", "") or a.get("title", ""))
            for c in cs:
                chunks.append(c)
                owners.append(idx)
        self.chunk_texts = chunks
        self.chunk_embs = emb.encode(chunks) if chunks else np.zeros((0, self.doc_embs.shape[1]), "float32")
        self.rows = [[] for _ in assets]
        for r, o in enumerate(owners):
            self.rows[o].append(r)

    def retrieve(self, q, top_k=TOP_K):
        # ---- Stage 1: dense bi-encoder RECALL (wide candidate set) ----
        qv = self.emb.encode(q["query_text"], is_query=True)[0]
        doc_sim = self.doc_embs @ qv
        cm = self.chunk_embs @ qv if self.chunk_embs.shape[0] else None
        best_row, chunk_max = {}, np.empty(len(self.assets))
        for i in range(len(self.assets)):
            if self.rows[i] and cm is not None:
                rows = self.rows[i]
                j = int(rows[int(np.argmax(cm[rows]))])
                best_row[i] = j
                chunk_max[i] = cm[j]
            else:
                chunk_max[i] = doc_sim[i]
        dense = DENSE_DOC_W * doc_sim + DENSE_CHUNK_W * chunk_max
        cand = [int(i) for i in np.argsort(-dense)[:DENSE_TOP_N]]

        # ---- Stage 2: cross-encoder RERANK (passage = title + desc + best chunk) ----
        passages = []
        for idx in cand:
            a = self.assets[idx]
            best = self.chunk_texts[best_row[idx]] if idx in best_row else ""
            passages.append(". ".join(p for p in [a.get("title", ""),
                                                  (a.get("description", "") or "")[:400],
                                                  best[:1200]] if p))
        logits = self.reranker.scores(q["query_text"], passages)

        # ---- Stage 3: objective tie-breakers (subject guard + attention-span) ----
        scored = []
        for k, idx in enumerate(cand):
            a = self.assets[idx]
            adj = logits[k]
            if a.get("subject") and a["subject"] != q["subject"]:
                adj -= OFF_SUBJECT_PENALTY
            df = duration_fit(a.get("duration_s"), q.get("attention_min"))
            adj -= DURATION_PENALTY_SCALE * (1.0 - df)
            scored.append((adj, logits[k], df, idx, float(dense[idx])))
        scored.sort(key=lambda x: -x[0])

        res = []
        for rank, (adj, logit, df, idx, d) in enumerate(scored[:top_k], 1):
            a = self.assets[idx]
            res.append({"rank": rank, "score": round(float(adj), 4),
                        "relevance": round(_sigmoid(logit), 3),
                        "low_confidence": bool(logit < REL_THRESHOLD_LOGIT),
                        "title": a["title"], "url": a["url"],
                        "channel": a.get("channel", ""), "duration_s": a.get("duration_s"),
                        "sub": {"reranker_logit": round(float(logit), 3),
                                "dense": round(d, 3), "duration": round(df, 3)}})
        return res


# --------------------------------------------------------------------------- #
# 5) optional corpus harvest (yt-dlp; only runs with --harvest; still no LLM)
# --------------------------------------------------------------------------- #
def harvest(questions):
    import subprocess
    import time
    import html
    import hashlib
    import requests
    YTDLP = os.path.join(os.path.dirname(os.sys.executable), "yt-dlp")
    CC = "EgIwAQ%253D%253D"
    UA = "Mozilla/5.0 (X11; Linux x86_64) Chrome/124.0 Safari/537.36"
    cache = os.path.join(ROOT, "corpus", "cache")
    for d in ("search", "meta", "text"):
        os.makedirs(os.path.join(cache, d), exist_ok=True)

    def run(cmd, to=120):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=to)
            return p.returncode, p.stdout
        except subprocess.TimeoutExpired:
            return 124, ""

    def yt_search(query, n=6):
        cp = os.path.join(cache, "search", hashlib.md5(query.encode()).hexdigest()[:16] + ".json")
        if os.path.exists(cp):
            return json.load(open(cp))
        url = f"https://www.youtube.com/results?search_query={requests.utils.quote(query)}&sp={CC}"
        _, out = run([YTDLP, "--flat-playlist", "--no-warnings", "--playlist-end", str(n),
                      "--print", "%(id)s", url])
        ids = [x.strip() for x in out.splitlines() if re.fullmatch(r'[\w-]{11}', x.strip())][:n]
        json.dump(ids, open(cp, "w"))
        time.sleep(0.6)
        return ids

    def meta(vid):
        cp = os.path.join(cache, "meta", vid + ".json")
        if os.path.exists(cp):
            return json.load(open(cp))
        _, out = run([YTDLP, "-J", "--no-warnings", "--skip-download",
                      "--ignore-no-formats-error", "--no-check-formats",
                      f"https://www.youtube.com/watch?v={vid}"], 90)
        try:
            d = json.loads(out)
            slim = {k: d.get(k) for k in ("id", "title", "description", "channel",
                    "duration", "license", "categories", "tags", "webpage_url")}
            slim["subtitles"] = d.get("subtitles") or {}
            slim["automatic_captions"] = d.get("automatic_captions") or {}
        except Exception:
            slim = {"id": vid, "_err": True}
        json.dump(slim, open(cp, "w"))
        time.sleep(0.4)
        return slim

    def transcript(m):
        cp = os.path.join(cache, "text", m["id"] + ".json")
        if os.path.exists(cp):
            d = json.load(open(cp))
            return d["text"], d["src"]
        text, src = "", "none"
        for pool, s in ((m.get("subtitles") or {}, "manual"), (m.get("automatic_captions") or {}, "auto")):
            k = next((x for x in ("en", "en-US", "en-GB", "en-orig") if x in pool),
                     next((x for x in pool if x.startswith("en")), None))
            if not k:
                continue
            tr = {t.get("ext"): t for t in pool[k] if t.get("url")}
            ext = next((e for e in ("srv1", "json3", "vtt") if e in tr), None)
            if not ext:
                continue
            try:
                r = requests.get(tr[ext]["url"], headers={"User-Agent": UA}, timeout=30)
                raw = r.text
                if ext == "srv1":
                    text = " ".join(html.unescape(re.sub(r'<[^>]+>', '', p)).strip()
                                    for p in re.findall(r'<text[^>]*>(.*?)</text>', raw, re.S))
                elif ext == "json3":
                    text = " ".join("".join(s.get("utf8", "") for s in ev.get("segs", [])).replace("\n", " ").strip()
                                    for ev in json.loads(raw).get("events", []))
                else:
                    text = " ".join(l.strip() for l in raw.splitlines()
                                    if l.strip() and "-->" not in l and not l.strip().isdigit()
                                    and not l.startswith(("WEBVTT", "Kind:", "Language:")))
                text = re.sub(r'\s+', ' ', text).strip()
                if len(text.split()) >= 30:
                    src = s
                    break
            except Exception:
                continue
        json.dump({"text": text, "src": src}, open(cp, "w"))
        return text, src

    # search terms: topic / big-idea / KP-keywords, deduped by (subject, topic)
    groups, extra = {}, [
        ("Physics", "Fermi estimation order of magnitude problems"),
        ("Physics", "dimensional analysis physics explained tutorial"),
        ("Biology", "xylem and phloem explained"),
        ("Biology", "speciation allopatric sympatric explained"),
        ("Mathematics", "quadratic functions real world applications maximum minimum"),
        ("Mathematics", "unit circle sine cosine explained for beginners"),
        ("Computer Science", "types of AI rule based expert systems machine learning deep learning"),
        ("Computer Science", "explanatory versus predictive modeling regression"),
        ("Computer Science", "introduction to neural networks for beginners"),
        ("Computer Science", "RAG vs fine tuning large language models explained"),
    ]
    for q in questions:
        if q["round"] != "初賽":          # corpus is harvested from 初賽 topics ONLY
            continue
        key = (q["subject"], (q["topic"] or q["big_idea"]).lower())
        g = groups.setdefault(key, {"subject": q["subject"], "topic": q["topic"],
                                    "big": q["big_idea"], "kps": q["key_points"]})
    searches = []
    for g in groups.values():
        kw = " ".join(dict.fromkeys(content_tokens(" ".join(g["kps"]))).keys()).split()[:9]
        for s in dict.fromkeys([g["topic"], f"{g['big']} {g['subject']}", " ".join(kw) + " " + g["subject"]]):
            if s.strip():
                searches.append((g["subject"], s.strip()))
    searches += extra

    cand = {}
    for subj, s in searches:
        for vid in yt_search(s):
            cand.setdefault(vid, set()).add(subj)
    print(f"[harvest] {len(searches)} searches -> {len(cand)} candidates")

    assets = []
    for vid, subs in cand.items():
        m = meta(vid)
        if m.get("_err") or "creative commons" not in (m.get("license") or "").lower():
            continue
        dur = m.get("duration") or 0
        if dur and not (60 <= dur <= 2700):
            continue
        text, src = transcript(m)
        blob = " ".join(str(m.get(k, "")) for k in ("title", "description", "channel"))
        sig = subject_signals(blob)
        assets.append({"video_id": vid, "url": m.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}",
                       "title": m.get("title") or "", "channel": m.get("channel") or "",
                       "duration_s": dur, "license": m.get("license") or "",
                       "categories": m.get("categories") or [], "tags": (m.get("tags") or [])[:25],
                       "description": (m.get("description") or "")[:2000],
                       "subject": (sorted(subs)[0] if subs else (sorted(sig)[0] if sig else "")),
                       "transcript": text, "transcript_source": src, "n_words": len(text.split())})
    os.makedirs(os.path.dirname(CORPUS), exist_ok=True)
    with open(CORPUS, "w", encoding="utf-8") as f:
        for a in assets:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")
    print(f"[harvest] kept {len(assets)} CC videos -> {CORPUS}")


# --------------------------------------------------------------------------- #
# 6) output: one result file (raw input + found video + URL per question)
# --------------------------------------------------------------------------- #
def fmt_dur(s):
    if not s:
        return "?"
    m, sec = divmod(int(s), 60)
    return f"{m}:{sec:02d}"


def write_results(questions, retriever, round_filter):
    rows = [q for q in questions if (round_filter == "all" or q["round"] == round_filter)]
    rows.sort(key=lambda q: q["id"])
    stem = "初賽_檢索結果" if round_filter == "初賽" else f"檢索結果_{round_filter}"
    md_path = os.path.join(ROOT, stem + ".md")
    jsonl_path = os.path.join(ROOT, stem + ".jsonl")

    L = [f"# 檢索結果 — {round_filter}（每題一部 CC 教學影片）\n",
         "兩階段檢索:dense 向量召回 → cross-encoder 重排序(**無生成式 LLM**)。"
         "每題附相關度、原始比賽 input 與影片 URL。\n",
         f"共 {len(rows)} 題。\n", "---\n"]
    records = []
    for q in rows:
        best = (retriever.retrieve(q) or [None])[0]
        # ---- markdown ----
        L.append(f"## 第 {q['id']} 題　[{q['subject']} | {q['round']} | "
                 f"{q['instructor']} | {q['group']} | {q['qnum']}]\n")
        L.append("**找到的影片**")
        if best:
            flag = "　⚠️ 低信心(可能語料缺口)" if best.get("low_confidence") else ""
            L.append(f"- ▶ [{best['title']}]({best['url']})")
            L.append(f"- 頻道:{best['channel']}　長度:{fmt_dur(best['duration_s'])}　"
                     f"相關度:{best['relevance']}{flag}")
        else:
            L.append("- (無)")
        L.append("\n<details><summary>原始比賽 input(原文)</summary>\n")
        L.append("**course requirement**\n")
        L.append("```")
        L.append(q["course_requirement"])
        L.append("```")
        L.append("**student persona**\n")
        L.append("```")
        L.append(q["student_persona"])
        L.append("```\n</details>\n")
        # ---- jsonl record ----
        records.append({
            "id": q["id"], "subject": q["subject"], "round": q["round"],
            "instructor": q["instructor"], "group": q["group"], "qnum": q["qnum"],
            "topic": q["topic"], "big_idea": q["big_idea"],
            "grade_num": q["grade_num"], "attention_min": q["attention_min"],
            "video": ({"title": best["title"], "url": best["url"],
                       "channel": best["channel"], "duration_s": best["duration_s"],
                       "relevance": best["relevance"], "low_confidence": best["low_confidence"],
                       "score": best["score"], "subscores": best["sub"]}
                      if best else None),
            "course_requirement": q["course_requirement"],
            "student_persona": q["student_persona"],
        })

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[output] {len(rows)} questions -> {md_path}")
    print(f"[output] {len(rows)} questions -> {jsonl_path}")
    return md_path


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="LLM-free static asset retrieval baseline")
    ap.add_argument("--round", default="初賽", help="初賽 (default) | 熱身賽 R2 | all")
    ap.add_argument("--harvest", action="store_true", help="rebuild the CC corpus from the web first")
    args = ap.parse_args()

    questions = parse_questions()
    print(f"[parse] {len(questions)} questions")
    if args.harvest or not os.path.exists(CORPUS):
        harvest(questions)
    assets = [json.loads(l) for l in open(CORPUS, encoding="utf-8") if l.strip()]
    print(f"[corpus] {len(assets)} CC videos")
    retriever = Retriever(assets, Embedder(), CrossEncoder())
    write_results(questions, retriever, args.round)


if __name__ == "__main__":
    main()
