"""Measure retrieval on a public benchmark and draw the README chart: pip install datasets matplotlib, python evaluate.py

Every paragraph in the SQuAD validation set is indexed with the app's own chunking and embedding model. For 1,000
random questions, a retrieval counts as a hit when a returned chunk comes from the right paragraph.
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from langchain_core.documents import Document

from rag import SPLITTER, HybridIndex, fuse, load_embeddings

KS = [1, 2, 4, 8]
DOCS = Path(__file__).parent / "docs"
DOCS.mkdir(exist_ok=True)

rows = load_dataset("rajpurkar/squad", split="validation")
paragraphs = list(dict.fromkeys(rows["context"]))
number = {p: i for i, p in enumerate(paragraphs)}
chunks, owner = [], []
for i, p in enumerate(paragraphs):
    for c in SPLITTER.split_text(p):
        chunks.append(c)
        owner.append(i)
sample = random.Random(42).sample(range(len(rows)), 1000)
questions = [(rows[i]["question"], number[rows[i]["context"]]) for i in sample]
index = HybridIndex([Document(page_content=c) for c in chunks], load_embeddings())

found = {"Embeddings only": [], "Keywords only": [], "Hybrid (used in the app)": []}
for question, truth in questions:
    dense, lexical = index.by_meaning(question), index.by_keyword(question)
    for name, ranking in zip(found, (dense, lexical, fuse(dense, lexical))):
        found[name].append([owner[i] == truth for i in ranking[:max(KS)]])
hits = {name: {f"hit@{k}": round(sum(any(r[:k]) for r in rows_) / len(rows_), 3) for k in KS} for name, rows_ in found.items()}
out = {"benchmark": "SQuAD v1.1 validation", "paragraphs": len(paragraphs), "chunks": len(chunks), "questions": len(questions), "results": hits}
(DOCS / "retrieval.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
fig, ax = plt.subplots(figsize=(8.5, 4.2))
x = np.arange(len(KS))
for j, ((name, h), colour) in enumerate(zip(hits.items(), ("#2563EB", "#94A3B8", "#0F766E"))):
    bars = ax.bar(x + (j - 1) * 0.27, h.values(), 0.25, label=name, color=colour)
    ax.bar_label(bars, fmt=lambda v: f"{v:.0%}", fontsize=8.5)
ax.set_xticks(x, [f"Top {k}" for k in KS])
ax.set_ylim(0, 1.18)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set(title=f"Right paragraph found, {len(questions):,} questions over {len(paragraphs):,} paragraphs", xlabel="Chunks retrieved")
ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=3, columnspacing=1)
fig.tight_layout()
fig.savefig(DOCS / "retrieval.png")
