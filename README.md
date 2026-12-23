# Semantic Search with Embeddings — Workora GenAI Internship (Task 4)

This repository completes **Task 4: Semantic Search with Embeddings** by indexing a Help Desk JSON knowledge base (`18` articles) and comparing **BM25 Keyword Search** against **Dense Vector Embedding Search (`sentence-transformers/all-MiniLM-L6-v2` + Cosine Similarity)** across `12` evaluation queries.

## Quick Launch in Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay0779/workora-semantic-search-embeddings/blob/main/notebooks/semantic_search_colab.ipynb)

Direct Colab URL:
`https://colab.research.google.com/github/akshay0779/workora-semantic-search-embeddings/blob/main/notebooks/semantic_search_colab.ipynb`

## Repository Structure
- `data/help_desk_articles.json` — 18 structured Help Desk articles (Authentication, Billing, Data & Exports, Developer API, Privacy, Mobile, Performance, Hardware)
- `data/eval_queries.json` — 12 evaluation queries across `synonym_gap`, `conceptual`, and `exact_term` categories
- `src/search_engine.py` — Pure-Python Okapi BM25 retriever, `EmbeddingSearchIndex` (cosine similarity), and `Recall@1` / `Recall@3` / `MRR@3` evaluator
- `notebooks/semantic_search_colab.ipynb` — Google Colab notebook running `all-MiniLM-L6-v2` embeddings vs. BM25 side by side
- `tests/test_search.py` — Unit tests verifying dataset schema, BM25 ranking, cosine similarity math, and notebook Python syntax

## Run BM25 Baseline & Tests Locally
```bash
python src/search_engine.py
python -m unittest discover -s tests -v
```
