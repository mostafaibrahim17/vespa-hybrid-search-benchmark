# Evaluating Hybrid Search In and Out of Domain with Vespa

Companion notebook for the article *Evaluating Hybrid Search In and Out of Domain with Vespa*.

It builds a faceted product search engine on Vespa Cloud, then measures six ranking methods
(`bm25`, `vector`, `hybrid`, `hybrid_rrf`, `hybrid_norm`, and a cross-encoder reranker) with
NDCG@10 against human relevance ratings, first in-domain (Amazon ESCI) and then out-of-domain
(NFCorpus, a BEIR medical benchmark). The headline result: dense vector search tops the in-domain
field but collapses to last out-of-domain, while hybrid stays reliable in both.

## Running it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mostafaibrahim17/vespa-hybrid-search-benchmark/blob/main/vespa-hybrid-benchmark-notebook.ipynb)

The notebook runs end to end on a Vespa Cloud free trial. It downloads the ESCI catalog, the
NFCorpus dataset, and the embedding and cross-encoder models on first run, so no extra data files
are needed. Set your tenant with `VESPA_TENANT` and authenticate with `vespa auth login` (or an
API key) before running.

Outputs are saved in the notebook, so you can read every number and chart without running it.

## Contents

- `vespa-hybrid-benchmark-notebook.ipynb` — the full build, benchmark, significance test, and out-of-domain comparison
- `assets/` — the charts and diagrams used in the article
