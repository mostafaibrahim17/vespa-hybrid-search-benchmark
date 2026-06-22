# Faceted Hybrid Search on Vespa, and Which Ranker Wins

Build a faceted product-search engine on Vespa Cloud, then benchmark six ranking methods with NDCG@10 against human relevance labels: first in-domain (Amazon ESCI), then out-of-domain (NFCorpus, a BEIR medical benchmark). The point isn't to crown a single winner. It's to show how the winner *changes* when the corpus drifts away from what the embedding model was trained on.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mostafaibrahim17/vespa-hybrid-search-benchmark/blob/main/vespa-hybrid-benchmark-notebook.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Powered by Vespa](https://img.shields.io/badge/powered%20by-Vespa-ff5733)](https://vespa.ai)
[![Evaluated on BEIR](https://img.shields.io/badge/evaluated%20on-BEIR%2FNFCorpus-orange)](https://github.com/beir-cellar/beir)
[![Dataset: Amazon ESCI](https://img.shields.io/badge/dataset-Amazon%20ESCI-232f3e)](https://github.com/amazon-science/esci-data)

> **TL;DR.** In-domain, the cross-encoder reranker wins (NDCG@10 **0.649**) and dense vector is the strongest first-stage retriever (**0.627**) — but the gap between vector and normalized hybrid is small and *significant* (+0.022, p=0.015), not a tie. Move the same six methods to out-of-domain medical text and vector **collapses to last** (**0.302**), while a cheap normalized hybrid (**0.346**) *matches* the far more expensive cross-encoder (**0.346**). Embeddings are domain-fragile; normalized hybrid is the safe default when you can't guarantee your corpus looks like the encoder's training data. This is the [BEIR](https://arxiv.org/abs/2104.08663) finding, reproduced end to end on one Vespa Cloud free-trial app.

<p align="center">
  <img src="assets/in-vs-out-domain.png" width="820"
       alt="Two-panel NDCG@10 bar chart for six ranking methods across two domains. Left (in-domain, Amazon ESCI, 500 queries): BM25 0.527, hybrid naive 0.544, hybrid RRF 0.605, hybrid norm 0.606, vector 0.627, cross-encoder 0.649 — the cross-encoder wins. Right (out-of-domain, NFCorpus, 323 queries): BM25 0.324, hybrid naive 0.330, hybrid RRF 0.333, hybrid norm 0.346, vector 0.302, cross-encoder 0.346 — vector collapses to last while hybrid norm ties the cross-encoder." />
  <br/>
  <em>Same six methods, two domains. Vector goes from strongest first-stage retriever to worst; out of domain, normalized hybrid matches the cross-encoder.</em>
</p>

---

## Contents

- [Results](#results)
- [Statistical significance](#statistical-significance)
- [How it works](#how-it-works)
- [The six ranking methods](#the-six-ranking-methods)
- [Faceting in the same query](#faceting-in-the-same-query)
- [Reproduce it](#reproduce-it)
- [Notebook walkthrough](#notebook-walkthrough)
- [Datasets and prerequisites](#datasets-and-prerequisites)
- [Repository contents](#repository-contents)

---

## Results

All scores are NDCG@10 against graded human relevance labels. Winners in **bold**.

### In-domain: Amazon ESCI (500 labeled queries, 10k-product catalog)

| Method | NDCG@10 |
|---|---|
| BM25 (lexical) | 0.527 |
| hybrid (naive product) | 0.544 |
| hybrid RRF | 0.605 |
| hybrid norm | 0.606 |
| vector (dense ANN) | 0.627 |
| **cross-encoder rerank** | **0.649** |

On familiar e-commerce text the methods cluster, then separate. The cross-encoder reranker wins overall. Among first-stage retrievers, dense vector leads — and unlike the earlier run, that lead over normalized hybrid is statistically significant (see below).

<p align="center">
  <img src="assets/ndcg-overall.png" width="640"
       alt="In-domain NDCG@10 bar chart over 500 labeled ESCI queries: BM25 0.527, hybrid naive 0.544, hybrid RRF 0.605, hybrid norm 0.606, cross-encoder 0.649, vector 0.627. The cross-encoder bar is highest." />
  <br/>
  <em>In-domain NDCG@10 across all six methods (500 ESCI queries).</em>
</p>

### Out-of-domain: NFCorpus (323 medical queries, 3,633 abstracts)

| Method | NDCG@10 |
|---|---|
| vector (dense ANN) | 0.302 |
| BM25 (lexical) | 0.324 |
| hybrid (naive product) | 0.330 |
| hybrid RRF | 0.333 |
| **hybrid norm** | **0.346** |
| **cross-encoder rerank** | **0.346** |

The ordering inverts. The e5 embedder was never trained on clinical or nutrition language, so dense retrieval drops *below* plain BM25 — to last, in fact. Lexical overlap recovers ground, and normalized hybrid fusion, which keeps both signals on a comparable scale, comes out on top. The headline: out of domain, the cheap normalized hybrid (0.346) **matches** the far more expensive cross-encoder (0.346), so you don't have to pay for second-stage reranking to get the best score here.

<p align="center">
  <img src="assets/ndcg-nfcorpus.png" width="640"
       alt="Out-of-domain NDCG@10 bar chart over 323 NFCorpus medical queries: BM25 0.324, hybrid naive 0.330, hybrid RRF 0.333, hybrid norm 0.346, cross-encoder 0.346, vector 0.302. Vector is the lowest bar; hybrid norm and cross-encoder tie at the top." />
  <br/>
  <em>Out-of-domain NDCG@10 (323 NFCorpus queries). Vector is last; hybrid norm ties the cross-encoder.</em>
</p>

---

## Statistical significance

Differences are tested with a **paired bootstrap** over the per-query NDCG@10 scores: 10,000 resamples, seed 0, two-sided p-values and 95% confidence intervals (in-domain ESCI run).

| Comparison | Δ NDCG@10 | 95% CI | p | Verdict |
|---|---|---|---|---|
| hybrid − BM25 | +0.017 | [+0.005, +0.029] | 0.005 | significant |
| hybrid_norm − hybrid | +0.062 | [+0.053, +0.071] | <0.001 | significant |
| hybrid_norm − BM25 | +0.079 | [+0.065, +0.093] | <0.001 | significant |
| cross-encoder − hybrid_norm | +0.044 | [+0.031, +0.056] | <0.001 | significant |
| vector − cross-encoder | −0.022 | [−0.042, −0.001] | 0.038 | significant |
| vector − hybrid_norm | +0.022 | [+0.004, +0.040] | 0.015 | significant |

A few things fall out of this. Normalized fusion is a real, significant lift over both BM25 and naive hybrid. The cross-encoder is a significant step above normalized hybrid, and vector trails the cross-encoder by a significant −0.022. And **vector beats normalized hybrid in-domain by a significant +0.022** (p=0.015) — it's a real edge, not a tie — which makes vector's out-of-domain collapse to last land all the harder.

---

## How it works

<p align="center">
  <img src="assets/architecture.png" width="820"
       alt="Hybrid search pipeline on Vespa Cloud: a query fans out to a BM25 lexical branch and a vector ANN (HNSW) branch inside one Vespa app; both merge into hybrid fusion (RRF or normalized), then a cross-encoder rerank, producing ranked results plus facets. Two corpora feed the system: ESCI 10k products and NFCorpus 3.6k docs, scored by NDCG@10." />
  <br/>
  <em>One Vespa app, one query. Lexical and vector retrieval run in parallel, fuse, rerank, and return facets — all server-side, scored by NDCG@10.</em>
</p>

Every query is a single Vespa request that does retrieval, fusion, optional reranking, and faceted grouping in one round trip. The dense and lexical arms run together; a **rank profile** picks which scoring strategy applies. Both models run *inside* the engine as container components — no external inference service to stand up:

- The embedder, `intfloat/e5-small-v2`, is a 384-dim bi-encoder (~133 MB ONNX) applied with `query:` / `passage:` task prefixes.
- The reranker, `Xenova/ms-marco-MiniLM-L-6-v2`, is an int8-quantized ONNX cross-encoder shipped in the app package.

---

## The six ranking methods

| Method | What it does |
|---|---|
| **BM25** | Classic lexical term matching (TF-IDF with saturation). No embeddings; generalizes well because it only needs token overlap. |
| **vector** | Dense ANN retrieval over e5 embeddings via an HNSW index (the `semantic` profile); scored by `closeness(field, embedding)` in [0, 1]. Strongest first-stage retriever in-domain, last out-of-domain. |
| **hybrid** | Naive fusion: `closeness * (1 + bm25(title) + bm25(description))`. The catch is that the unbounded BM25 term can drown out the bounded closeness signal. |
| **hybrid RRF** | Reciprocal Rank Fusion in a `global-phase` rerank; it combines the *ranks* of the two arms, so it's immune to score-scale mismatch. |
| **hybrid norm** | `normalize_linear(lexical) + normalize_linear(semantic)`: both signals get pushed onto [0, 1] before adding, so neither dominates. The most reliable method across domains here, and the one that ties the cross-encoder out of domain. |
| **cross-encoder** | Second-stage reranker (`hybrid_xe`): an ONNX cross-encoder rescores the top candidates (`rerank-count: 24`) by reading the query and document *together*. Most accurate in-domain, slowest (~1.4s/query on a trial node). |

---

## Faceting in the same query

Retrieval and aggregation aren't separate passes. A single Vespa grouping clause returns exact facet counts over the matched set, right alongside the ranked hits. The figures below all come from the hybrid match set for `phone case` (821 matched products).

<p align="center">
  <img src="assets/hybrid-signals.png" width="760"
       alt="Two horizontal bar charts sharing a y-axis for the hybrid top-10 hits of 'phone case'. Left panel is the BM25 lexical signal (values from about 2.5 to 6.0); right panel is the vector closeness signal (values clustered around 0.61 to 0.64). The same ten items rank differently under each signal." />
  <br/>
  <em>Why fuse at all: for the top-10 of <code>phone case</code>, the lexical (BM25) and vector (closeness) signals disagree per item, yet both surface real phone cases. Hybrid uses both.</em>
</p>

<p align="center">
  <img src="assets/category-facets.png" width="440"
       alt="Horizontal bar chart of category facet counts over the hybrid match set for 'phone case', sorted descending: Beauty 147, Toys 136, Sports 130, Electronics 112, Apparel 107, Tools 96, Home & Kitchen 93. Sum = 821." />
  <img src="assets/price-histogram.png" width="440"
       alt="Vertical histogram of price buckets (fixedwidth $50) over the same hybrid match set for 'phone case', ten buckets from $0 to $500 with counts between 65 and 92. Sum = 821." />
  <br/>
  <em>Category facets and a $50-bucket price histogram, each computed server-side in one grouping clause over the exact hybrid match set (sum = 821).</em>
</p>

The notebook also covers nested grouping (category, then brand), pre-filtered hybrid queries (`price < 100` applied as a pre-filter on the vector arm), and an HNSW recall check against exact nearest-neighbor. Note: `price` and `category` are synthesized deterministically from `product_id`, since ESCI ships neither.

---

## Reproduce it

**Prerequisites**

- Python 3.10+
- A [Vespa Cloud](https://cloud.vespa.ai/) free-trial account. The whole benchmark fits in the free tier (HNSW, grouping, and in-engine embedders are all included).
- Your Vespa tenant set as `VESPA_TENANT`, authenticated via `vespa auth login` (or an API key in `VESPA_CLOUD_KEY_CONTENT`).

**Run the notebook** (no local setup, recommended):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mostafaibrahim17/vespa-hybrid-search-benchmark/blob/main/vespa-hybrid-benchmark-notebook.ipynb)

Set `VESPA_TENANT` in the provisioning cell, then **Run All**. The notebook pulls the ESCI catalog, the NFCorpus dataset, and the embedding plus cross-encoder models on first run. No data files to manage.

**What to expect on a trial node:** feeding 10k ESCI products takes ~15–20 min (embeddings are computed on the content node at feed time, ~95s/1k). The 500-query in-domain evaluation runs ~46 min across all six methods (~2,742s); the out-of-domain NFCorpus pass (3,633 docs, 323 queries) runs ~27 min+ (~1,627s+), with the cross-encoder adding ~1.4s/query. Every output and chart is saved in the notebook, so you can read the numbers without running a thing.

---

## Notebook walkthrough

`vespa-hybrid-benchmark-notebook.ipynb` is the current notebook, in two parts.

**Part one — build the engine:**

1. **Provision Vespa Cloud.** Deploy a stub app to confirm the trial works.
2. **Schema, embedder, ingest.** Define the `product` schema with BM25 fields, an e5 embedding field (`tensor<float>(x[384])`), and six rank profiles; wire in the e5 embedder, the tokenizer, and the cross-encoder ONNX model; feed 10k ESCI products (price and category synthesized deterministically, since ESCI ships neither).
3. **Hybrid retrieval and faceting.** Lexical, vector, and hybrid queries, score-fusion vs. rank-fusion vs. cross-encoder rerank, category and price grouping, nested facets, pre-filtered hybrid, and an HNSW recall check.

**Part two — measure it:**

4. **In-domain (NDCG@10 plus significance).** 500 selected ESCI queries with E/S/C/I graded gains (1.0 / 0.1 / 0.01 / 0.0), scored across all six methods, with a 10,000-sample paired bootstrap.
5. **Out-of-domain rerun.** A separate `nfcorpus` Vespa app, same schema shape, BEIR NFCorpus fed and scored over 323 medical queries — including the cross-encoder. This is where the result flips: vector falls to last and normalized hybrid catches the reranker.

---

## Datasets and prerequisites

| Dataset | Role | Docs | Queries | Labels |
|---|---|---|---|---|
| [Amazon ESCI](https://github.com/amazon-science/esci-data) | In-domain (product search) | 10,000 US products | 500 selected | Exact / Substitute / Complement / Irrelevant, gains 1.0 / 0.1 / 0.01 / 0.0 |
| [NFCorpus (BEIR)](https://github.com/beir-cellar/beir) | Out-of-domain (medical IR) | 3,633 abstracts | 323 test | Graded relevance from BEIR qrels |

**Models** (both run in-engine inside Vespa, no external API):

- Embedder: [`intfloat/e5-small-v2`](https://huggingface.co/intfloat/e5-small-v2), a 384-dim bi-encoder (~133 MB ONNX), with `query:` / `passage:` task prefixes.
- Reranker: [`Xenova/ms-marco-MiniLM-L-6-v2`](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2), an int8-quantized ONNX cross-encoder, shipped in the app package.

---

## Repository contents

```
vespa-hybrid-benchmark-notebook.ipynb   The full build, benchmark, significance test, and out-of-domain comparison
README.md                                You are here
assets/                                  Charts and the architecture diagram used above and in the article
  architecture.png                       Pipeline diagram
  in-vs-out-domain.png                   Headline: six methods, two domains
  ndcg-overall.png                       In-domain NDCG@10 across all six methods (500 queries)
  ndcg-nfcorpus.png                      Out-of-domain NDCG@10 across all six methods (323 queries)
  hybrid-signals.png                     Lexical vs. vector signal for the top-10 of 'phone case'
  category-facets.png                    Server-side category facet counts (sum = 821)
  price-histogram.png                    Server-side $50-bucket price histogram (sum = 821)
```

This repository is the companion to the article *Faceted Hybrid Search on Vespa, and Which Ranker Wins*.
