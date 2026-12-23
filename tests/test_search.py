"""Tests for dataset integrity, BM25 baseline, cosine math, and Colab notebook syntax."""

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from search_engine import (
    BM25KeywordSearch,
    EmbeddingSearchIndex,
    cosine_similarity,
    evaluate_retriever,
)


class TestSemanticSearchProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.articles = json.loads(
            (ROOT / "data" / "help_desk_articles.json").read_text(encoding="utf-8")
        )
        cls.queries = json.loads(
            (ROOT / "data" / "eval_queries.json").read_text(encoding="utf-8")
        )

    def test_dataset_schema_and_query_targets(self) -> None:
        article_ids = {a["id"] for a in self.articles}
        self.assertEqual(len(self.articles), 18)
        self.assertEqual(len(self.queries), 12)
        for q in self.queries:
            self.assertIn(q["expected_id"], article_ids)

    def test_bm25_excels_on_exact_terms(self) -> None:
        bm25 = BM25KeywordSearch(self.articles)
        top_429 = bm25.search("HTTP 429 Retry-After header backoff", top_k=1)
        self.assertEqual(top_429[0][0], "KB-08")

        metrics = evaluate_retriever(bm25.search, self.queries, top_k=3)
        self.assertEqual(metrics["total"], 12)

    def test_cosine_similarity_and_embedding_index(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

        def toy_embed(texts: list[str]) -> list[list[float]]:
            vecs = []
            for t in texts:
                low = t.lower()
                vecs.append(
                    [
                        1.0 if ("2fa" in low or "phone app codes" in low) else 0.0,
                        1.0 if ("billing" in low or "billed twice" in low) else 0.0,
                    ]
                )
            return vecs

        idx = EmbeddingSearchIndex(self.articles, toy_embed)
        hits = idx.search("My phone app codes stopped working", top_k=1)
        self.assertEqual(hits[0][0], "KB-01")

    def test_notebook_valid_python_syntax(self) -> None:
        nb = json.loads(
            (ROOT / "notebooks" / "semantic_search_colab.ipynb").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for idx, cell in enumerate(code_cells):
            lines = [
                ln
                for ln in "".join(cell["source"]).splitlines()
                if not ln.lstrip().startswith(("!", "%"))
            ]
            ast.parse("\n".join(lines), filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main()
