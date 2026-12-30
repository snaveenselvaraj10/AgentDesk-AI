import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb

import rag
from ingest import (
    KB_PATH,
    chunk_knowledge_documents,
    ingest_knowledge_base,
    load_knowledge_documents,
)


def article(kb_id: str, title: str, symptoms: str, category: str = "VPN") -> str:
    return (
        f"KB ID: {kb_id}\n"
        f"Category: {category}\n"
        f"Title: {title}\n"
        "Symptoms:\n"
        f"- {symptoms}\n"
        "Resolution Steps:\n"
        "1. Restart the affected application and retry once.\n"
        "Escalation Criteria:\n"
        "- Escalate if the issue continues.\n"
    )


class FakeVector(list):
    def tolist(self) -> list[float]:
        return list(self)


class FakeVectors(list):
    def tolist(self) -> list[list[float]]:
        return [list(vector) for vector in self]


class FakeEmbeddings:
    def __init__(self) -> None:
        self.embedded_texts = []
        self.encode_options: list[dict[str, object]] = []
        self.query_texts: list[str] = []

    @staticmethod
    def _vector(text: str) -> list[float]:
        if "vpn" in text.lower():
            return [1.0, 0.0, 0.0]
        if "outlook" in text.lower():
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def encode(
        self,
        texts: str | list[str],
        **kwargs: object,
    ) -> FakeVector | FakeVectors:
        self.encode_options.append(kwargs)
        if isinstance(texts, str):
            self.query_texts.append(texts)
            return FakeVector(self._vector(texts))
        self.embedded_texts.extend(texts)
        return FakeVectors(self._vector(text) for text in texts)


class RagTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.temp_path = Path(self.temp_dir.name)
        self.kb_path = self.temp_path / "it_support_kb.txt"
        self.chroma_path = self.temp_path / "chroma_db"

    def write_articles(self, *articles: str) -> None:
        self.kb_path.write_text(
            "\n\n---\n\n".join(articles),
            encoding="utf-8",
        )

    def test_invalid_result_limits_never_start_retrieval(self) -> None:
        with patch.object(rag, "get_embedding_model") as load:
            for limit in (True, 0, -1, 1.5, "3"):
                with self.subTest(limit=limit):
                    result = rag.retrieve_knowledge("VPN", top_k=limit)
                    self.assertIn("top_k", result["error"])
                    self.assertEqual(result["results"], [])
            load.assert_not_called()

    def test_embedding_model_is_constructed_once(self) -> None:
        rag._embedding_model = None
        fake_model = object()
        with patch(
            "sentence_transformers.SentenceTransformer",
            return_value=fake_model,
        ) as constructor:
            first = rag.get_embedding_model()
            second = rag.get_embedding_model()

        self.assertIs(first, fake_model)
        self.assertIs(second, fake_model)
        constructor.assert_called_once()

    def test_loads_articles_and_preserves_metadata(self) -> None:
        documents = load_knowledge_documents(KB_PATH)

        self.assertEqual(len(documents), 50)
        self.assertEqual(documents[0].metadata["kb_id"], "KB-001")
        self.assertEqual(documents[0].metadata["category"], "Laptop hardware")
        self.assertEqual(documents[0].metadata["title"], "Laptop does not power on")
        self.assertEqual(documents[0].metadata["source"], "data/it_support_kb.txt")
        self.assertIn("Escalation Criteria:", documents[0].page_content)

    def test_long_article_is_split_with_metadata_preserved(self) -> None:
        self.write_articles(
            article("KB-LONG", "VPN troubleshooting", "vpn " * 1200)
        )
        chunks = chunk_knowledge_documents(load_knowledge_documents(self.kb_path))

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 800 for chunk in chunks))
        self.assertTrue(all(chunk.metadata["kb_id"] == "KB-LONG" for chunk in chunks))
        self.assertEqual(chunks[0].metadata["chunk_index"], 0)

    def test_retrieval_returns_content_source_metadata_and_distance(self) -> None:
        self.write_articles(article("KB-101", "VPN connection issue", "vpn will not connect"))
        embeddings = FakeEmbeddings()
        ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)

        with (
            patch.object(rag, "CHROMA_PATH", self.chroma_path),
            patch.object(rag, "get_embedding_model", return_value=embeddings),
        ):
            result = rag.retrieve_knowledge("vpn connection", top_k=1)

        self.assertIsNone(result["error"])
        self.assertEqual(result["query"], "vpn connection")
        self.assertEqual(len(result["results"]), 1)
        match = result["results"][0]
        self.assertIn("Symptoms:", match["content"])
        self.assertEqual(match["metadata"]["kb_id"], "KB-101")
        self.assertEqual(match["metadata"]["source"], "it_support_kb.txt")
        self.assertIsInstance(match["distance"], float)
        self.assertEqual(embeddings.encode_options[0]["batch_size"], 8)
        self.assertTrue(embeddings.encode_options[0]["normalize_embeddings"])

    def test_irrelevant_results_past_distance_threshold_are_excluded(self) -> None:
        self.write_articles(
            article("KB-101", "VPN connection issue", "vpn will not connect")
        )
        embeddings = FakeEmbeddings()
        ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)

        with (
            patch.object(rag, "CHROMA_PATH", self.chroma_path),
            patch.object(rag, "get_embedding_model", return_value=embeddings),
        ):
            result = rag.retrieve_knowledge("desktop wallpaper", top_k=1)

        self.assertIsNone(result["error"])
        self.assertEqual(result["results"], [])

    def test_software_installation_search_expands_to_catalog_procedures(self) -> None:
        self.write_articles(
            article(
                "KB-401",
                "Approved Outlook installation",
                "outlook install through managed software catalog",
                "Software installation",
            )
        )
        embeddings = FakeEmbeddings()
        ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)

        with (
            patch.object(rag, "CHROMA_PATH", self.chroma_path),
            patch.object(rag, "get_embedding_model", return_value=embeddings),
        ):
            result = rag.retrieve_knowledge("How do I install Outlook?", top_k=1)

        self.assertEqual(embeddings.query_texts, [
            "How do I install Outlook? approved application managed software catalog installation"
        ])
        self.assertEqual(result["results"][0]["metadata"]["kb_id"], "KB-401")

    def test_empty_query_returns_error_without_loading_model(self) -> None:
        with patch.object(rag, "get_embedding_model", side_effect=AssertionError):
            result = rag.retrieve_knowledge("   ")

        self.assertEqual(result["results"], [])
        self.assertIsNotNone(result["error"])

    def test_missing_database_returns_error_without_creating_it(self) -> None:
        missing_path = self.temp_path / "not_created"
        with (
            patch.object(rag, "CHROMA_PATH", missing_path),
            patch.object(rag, "get_embedding_model", side_effect=AssertionError),
        ):
            result = rag.retrieve_knowledge("VPN connection")

        self.assertEqual(result["results"], [])
        self.assertIn("Run python ingest.py", result["error"])
        self.assertFalse(missing_path.exists())

    def test_empty_collection_returns_error_without_loading_model(self) -> None:
        with chromadb.PersistentClient(path=str(self.chroma_path)) as client:
            client.get_or_create_collection(
                name=rag.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )

        with (
            patch.object(rag, "CHROMA_PATH", self.chroma_path),
            patch.object(rag, "get_embedding_model", side_effect=AssertionError),
        ):
            result = rag.retrieve_knowledge("VPN connection")

        self.assertEqual(result["results"], [])
        self.assertIn("contains no articles", result["error"])

    def test_reingesting_unchanged_articles_does_not_reembed_or_duplicate(self) -> None:
        self.write_articles(article("KB-201", "VPN access", "vpn cannot connect"))
        embeddings = FakeEmbeddings()

        first = ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)
        first_embedding_count = len(embeddings.embedded_texts)
        second = ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)
        with chromadb.PersistentClient(path=str(self.chroma_path)) as client:
            collection_count = client.get_collection(
                name=rag.COLLECTION_NAME
            ).count()

        self.assertEqual(first["added"], 1)
        self.assertEqual(first_embedding_count, 1)
        self.assertEqual(second["unchanged"], 1)
        self.assertEqual(second["embedded"], 0)
        self.assertEqual(len(embeddings.embedded_texts), first_embedding_count)
        self.assertEqual(collection_count, 1)

    def test_reingesting_updates_changed_article_and_removes_deleted_article(self) -> None:
        original = article("KB-301", "VPN access", "vpn cannot connect")
        removed = article("KB-302", "Outlook access", "outlook cannot open", "Outlook")
        self.write_articles(original, removed)
        embeddings = FakeEmbeddings()
        ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)

        updated = article(
            "KB-301",
            "VPN access",
            "vpn cannot connect after a network change",
        )
        self.write_articles(updated)
        stats = ingest_knowledge_base(self.kb_path, self.chroma_path, embeddings)
        with chromadb.PersistentClient(path=str(self.chroma_path)) as client:
            collection = client.get_collection(name=rag.COLLECTION_NAME)
            collection_count = collection.count()
            stored = collection.get(include=["documents", "metadatas"])

        self.assertEqual(stats["updated"], 1)
        self.assertEqual(stats["removed"], 1)
        self.assertEqual(collection_count, 1)
        self.assertEqual(stored["metadatas"][0]["kb_id"], "KB-301")
        self.assertIn("after a network change", stored["documents"][0])


if __name__ == "__main__":
    unittest.main()
