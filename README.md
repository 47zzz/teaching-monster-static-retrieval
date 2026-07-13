# Static Asset Retrieval Baseline — Teaching Monster

A **non-generative, LLM-free** baseline for the *Teaching Monster* teaching-quality
benchmark. Instead of *synthesizing* a lecture video for a teaching task, it
**retrieves the single best pre-existing, Creative-Commons–licensed, human-taught
video** from a frozen corpus. In the benchmark it is the analytical anchor for
*professional pedagogical logic* — deliberately **not** persona-adaptive.

Everything needed to reproduce the reported results is in this repo: the pipeline
(one self-contained script), the frozen corpus, the task inputs, and the reference
outputs. No generative language model is used anywhere; the two models it does use
are off-the-shelf pretrained checkpoints run **without any fine-tuning**, so the
output is deterministic and reproducible given the frozen corpus.

---

## What it does, in one picture

```
teaching task (course requirement + student persona)
        │
        ▼
  ┌───────────────┐   Stage 1 — RECALL (dense bi-encoder)
  │  257 CC videos │   embed the query, pull the 100 most similar videos
  └───────────────┘   model: BAAI/bge-small-en-v1.5
        │  100 candidates
        ▼
  ┌───────────────┐   Stage 2 — RERANK (cross-encoder)
  │  read deeper   │   jointly read query × each candidate, score true relevance
  └───────────────┘   model: cross-encoder/ms-marco-MiniLM-L-6-v2
        │  reranked
        ▼
  ┌───────────────┐   Stage 3 — OBJECTIVE ADJUSTMENTS (no model)
  │  subject guard │   penalise off-subject; penalise videos far longer than the
  │  + duration fit│   learner's attention span; flag low-confidence matches
  └───────────────┘
        │
        ▼
   top-1 video per question  (+ relevance score, + low-confidence flag)
```

The guiding idea across the three stages is **"look at fewer, read deeper"**: an
unbounded pool of web videos → 257 admissible ones → 100 plausible ones → 1 answer,
where each step reads the candidate more carefully than the last.

---

## Quick start

Requirements: Python 3.10+, a CUDA GPU (CPU works but is slower), and the packages
in `requirements.txt`. The two models (~110 MB total) download from the Hugging
Face Hub on first run.

```bash
pip install -r requirements.txt

# Reproduce the 32 preliminary-round (初賽) results from the frozen corpus.
# Runs in seconds on a GPU, needs no network once the models are cached.
python retrieval_workflow.py
```

This writes `初賽_檢索結果.md` (human-readable) and `初賽_檢索結果.jsonl`
(machine-readable) to the repo root. They should match the committed reference in
[`results/`](results/) — verified bit-for-bit on an RTX 6000 Ada.

```bash
# Verify reproduction:
diff <(python retrieval_workflow.py >/dev/null; cat 初賽_檢索結果.jsonl) results/初賽_檢索結果.jsonl
```

Other modes:

```bash
python retrieval_workflow.py --round all   # run all 64 tasks, not just the 32 初賽 ones
python retrieval_workflow.py --harvest     # (advanced) rebuild the corpus from YouTube — see caveat below
```

> ⚠️ **Do not run `--harvest` if you want to reproduce the reported numbers.** It
> queries live YouTube and **overwrites** `corpus/assets.jsonl`; the harvested set
> will differ from the frozen one. The frozen corpus is the only guarantee of
> reproducibility, so treat `corpus/assets.jsonl` as read-only.

---

## The pipeline, stage by stage

**Input.** Each teaching task is a `course_requirement` (Big Idea, Topic, Bloom
levels, Learning Objectives, Key Knowledge Points) plus a `student_persona` (Grade,
Attention Span, Background). The 64 tasks live in `題目轉換結果.txt`; the reported
deliverable is the 32 preliminary-round tasks, one top-1 video each.

**Stage 0 — the frozen corpus (built once).** For every 初賽 subject/topic, the
harvester runs Creative-Commons–filtered YouTube searches, verifies each video's
license individually, keeps its metadata and English transcript **when available
(236 of 257)**, filters by duration, and deduplicates. The result is a frozen set
of **257 videos** stored as metadata + transcripts (no downloaded media) in
`corpus/assets.jsonl`. Freezing the pool is what makes retrieval reproducible and
makes "no good answer exists" a meaningful, checkable claim. *(The search terms are
generated automatically from each task, plus a small hand-written list for a few
sparsely-covered topics — see `harvest()` in the script.)*

**Stage 1 — dense recall (bi-encoder).** The query is built from the subject and
course requirement **only** (the persona is deliberately excluded from content
matching). A dense bi-encoder (`bge-small-en-v1.5`) embeds the query and every
video (document-level + transcript-chunk vectors), and the 100 most similar videos
are kept. This stage is cheap and optimised for *recall* — its only job is to not
lose a good video before the expensive step.

**Stage 2 — rerank (cross-encoder).** A cross-encoder (`ms-marco-MiniLM-L-6-v2`)
reads the query **together with** each candidate (title + truncated description +
best-matching transcript chunk) and scores genuine instructional relevance. This is
the standard retrieve-and-rerank design (Nogueira & Cho 2019). It mitigates a
weakness of dense recall observed directly in this corpus: dense similarity rewards
surface term overlap and can be fooled by a video that merely *mentions* the
keywords rather than *teaching* them. (Rerankers reduce but do not eliminate this
bias — hence the low-confidence flag below.)

**Stage 3 — objective adjustments (no model).** Two transparent, rule-based
tweaks: a penalty if the video's subject differs from the query's, and a penalty
when a video runs far longer than the learner's attention span. The top-ranked
video is **always returned** as the answer, but if its relevance falls below 0.5 it
is **flagged low-confidence** — a disclosed probable corpus gap, not a hidden one.

---

## What actually depends on the student persona

Short answer: **almost nothing — by design.** Of the three persona fields:

- **Attention Span** is the *only* one that can change the ranking, and only as an
  objective duration constraint in Stage 3 (penalise videos much longer than the
  span). It never touches content matching.
- **Grade** and **Background Knowledge** are parsed but **not used** in ranking;
  they only appear in the output record.

An ablation that hides the persona entirely (`experiments/ablation_no_persona.py`)
changes the top-1 video on **5 of 32** tasks — all five purely because the
attention-span constraint had shifted the choice between a longer and a shorter
video of the same topic. See [`docs/persona_ablation_對照.md`](docs/persona_ablation_對照.md)
for the full side-by-side.

```bash
python experiments/ablation_no_persona.py   # writes results/ablation_no_persona.json
```

---

## Repository layout

| Path | What it is |
|------|------------|
| `retrieval_workflow.py` | The entire pipeline: parse → (harvest) → embed → retrieve + rerank → write results. One self-contained, LLM-free script. |
| `corpus/assets.jsonl` | **Frozen** corpus — 257 CC videos as metadata + transcripts. Treat as read-only. |
| `題目轉換結果.txt` | The 64 raw teaching-task inputs. |
| `results/初賽_檢索結果.md` · `.jsonl` | Reference outputs for the 32 初賽 tasks (regenerate and diff to verify). |
| `docs/檢索流程說明.md` | Full architecture & design-decision write-up (zh-TW): why two-stage, why these models, chunking and penalty rationale. |
| `docs/persona_ablation_對照.md` | Persona-ablation comparison (zh-TW). |
| `experiments/ablation_no_persona.py` | Reproduces the persona ablation. |

---

## Design notes & references

- **Two stages, on purpose.** A bi-encoder is cheap but coarse; a cross-encoder is
  accurate but too slow to run over the whole corpus. Recall-then-rerank gets the
  cross-encoder's precision at the bi-encoder's cost — the classic funnel.
- **No generative LLM, no training.** Both models are off-the-shelf checkpoints;
  matching is embedding similarity + a cross-encoder relevance score + two objective
  rules. This is what makes the baseline deterministic and auditable.
- **Honest about gaps.** Because a keyword-baited match can still slip through, the
  system discloses low-confidence answers rather than pretending confidence.

Retrieve-and-rerank: Nogueira & Cho, *Passage Re-ranking with BERT*, 2019.
Keyword-injection bias in rerankers: Glockner et al., *Illusions of Relevance*, 2025.
Bi-encoder / cross-encoder pattern: the Sentence-Transformers retrieve-&-rerank recipe.
