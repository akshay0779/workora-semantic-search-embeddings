"""Keyword (BM25) and Semantic (Embedding + Cosine Similarity) search implementations."""

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "if", "in", "is", "it", "my", "of", "on", "or",
    "our", "that", "the", "this", "to", "what", "when", "why", "with", "you",
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer with basic stopword filtering."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def article_to_text(article: dict[str, object]) -> str:
    """Combine article title, tags, and content into an indexable string."""
    tags = " ".join(article.get("tags", []))  # type: ignore[arg-type]
    return f"{article['title']}. {article['category']}. {tags}. {article['content']}"


class BM25KeywordSearch:
    """Pure-Python Okapi BM25 lexical search over help desk articles."""

    def __init__(self, articles: list[dict[str, object]], k1: float = 1.5, b: float = 0.75):
        self.articles = articles
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(article_to_text(a)) for a in articles]
        self.doc_freqs: Counter[str] = Counter()
        for toks in self.doc_tokens:
            self.doc_freqs.update(set(toks))
        self.n_docs = len(articles)
        self.avg_dl = sum(len(t) for t in self.doc_tokens) / max(self.n_docs, 1)

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Return top_k (article_id, score) pairs ranked by BM25."""
        q_tokens = tokenize(query)
        scores: list[tuple[str, float]] = []
        for article, d_tokens in zip(self.articles, self.doc_tokens):
            tf_counts = Counter(d_tokens)
            dl = len(d_tokens)
            score = 0.0
            for term in q_tokens:
                tf = tf_counts.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avg_dl, 1e-9))
                score += self._idf(term) * (tf * (self.k1 + 1.0)) / denom
            scores.append((str(article["id"]), score))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores[:top_k]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two dense embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class EmbeddingSearchIndex:
    """Dense vector index ranking articles by cosine similarity."""

    def __init__(
        self,
        articles: list[dict[str, object]],
        embed_fn: Callable[[list[str]], list[list[float]]],
    ):
        self.articles = articles
        self.embed_fn = embed_fn
        corpus = [article_to_text(a) for a in articles]
        self.doc_vectors = self.embed_fn(corpus)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """Embed query and return top_k (article_id, cosine_similarity) pairs."""
        q_vec = self.embed_fn([query])[0]
        scored = [
            (str(article["id"]), cosine_similarity(q_vec, d_vec))
            for article, d_vec in zip(self.articles, self.doc_vectors)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


def evaluate_retriever(
    search_fn: Callable[[str, int], list[tuple[str, float]]],
    eval_queries: list[dict[str, str]],
    top_k: int = 3,
) -> dict[str, object]:
    """Compute Recall@1, Recall@3, MRR@3, and per-query ranking details."""
    r1 = 0
    r3 = 0
    mrr = 0.0
    details = []

    for item in eval_queries:
        results = search_fn(item["query"], top_k)
        ranked_ids = [doc_id for doc_id, _ in results]
        expected = item["expected_id"]

        rank = ranked_ids.index(expected) + 1 if expected in ranked_ids else None
        if rank == 1:
            r1 += 1
        if rank is not None and rank <= 3:
            r3 += 1
            mrr += 1.0 / rank

        details.append(
            {
                "query_id": item["query_id"],
                "query_type": item["query_type"],
                "expected_id": expected,
                "top_3": ranked_ids,
                "hit_rank": rank,
            }
        )

    total = len(eval_queries)
    return {
        "total": total,
        "recall_at_1": round(r1 / total, 3),
        "recall_at_3": round(r3 / total, 3),
        "mrr_at_3": round(mrr / total, 3),
        "details": details,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    articles = json.loads((root / "data" / "help_desk_articles.json").read_text(encoding="utf-8"))
    queries = json.loads((root / "data" / "eval_queries.json").read_text(encoding="utf-8"))

    bm25 = BM25KeywordSearch(articles)
    metrics = evaluate_retriever(bm25.search, queries, top_k=3)
    print(
        f"BM25 Baseline ({metrics['total']} queries): "
        f"Recall@1={metrics['recall_at_1']}, "
        f"Recall@3={metrics['recall_at_3']}, "
        f"MRR@3={metrics['mrr_at_3']}"
    )
    for d in metrics["details"]:
        print(f"  {d['query_id']} [{d['query_type']}]: expected={d['expected_id']} -> top3={d['top_3']} (rank={d['hit_rank']})")


if __name__ == "__main__":
    main()
