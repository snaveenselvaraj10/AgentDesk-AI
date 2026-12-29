from __future__ import annotations

import os
import re
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_PATH = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "it_support_kb"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_CACHE_PATH = PROJECT_ROOT / ".model_cache"
EMBEDDING_BATCH_SIZE = 8
EMBEDDING_MODEL_LOCK = Lock()
_embedding_model: SentenceTransformer | None = None
# Local relevant samples scored at or below 0.64; unrelated samples exceeded 0.72.
MAX_COSINE_DISTANCE = 0.65
_INSTALLATION_QUERY_PATTERN = re.compile(
    r"\b(?:install\w*|software\s+catalog|managed\s+(?:software|application)"
    r"\s+catalog|app(?:lication)?\s+catalog)\b",
    re.IGNORECASE,
)
_INSTALLATION_QUERY_EXPANSION = (
    "approved application managed software catalog installation"
)

os.environ.setdefault("HF_HOME", str(MODEL_CACHE_PATH))
os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", str(MODEL_CACHE_PATH))


def get_embedding_model() -> SentenceTransformer:
    """Create the shared CPU embedding model on first use."""
    global _embedding_model
    if _embedding_model is None:
        with EMBEDDING_MODEL_LOCK:
            if _embedding_model is None:
                from sentence_transformers import SentenceTransformer

                _embedding_model = SentenceTransformer(
                    EMBEDDING_MODEL_NAME,
                    device="cpu",
                    cache_folder=str(MODEL_CACHE_PATH),
                )
    return _embedding_model


def retrieve_knowledge(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search local IT support articles and return matches with metadata and distances."""
    if not isinstance(query, str) or not query.strip():
        return {
            "query": query if isinstance(query, str) else "",
            "results": [],
            "error": "Enter a non-empty search query.",
        }
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        return {
            "query": query,
            "results": [],
            "error": "top_k must be a positive integer.",
        }

    database_file = CHROMA_PATH / "chroma.sqlite3"
    if not database_file.is_file():
        return {
            "query": query,
            "results": [],
            "error": "The knowledge base is missing. Run python ingest.py first.",
        }

    import chromadb

    with chromadb.PersistentClient(path=str(CHROMA_PATH)) as client:
        collection_names = {collection.name for collection in client.list_collections()}
        if COLLECTION_NAME not in collection_names:
            return {
                "query": query,
                "results": [],
                "error": "The knowledge base collection is missing. Run python ingest.py first.",
            }

        collection = client.get_collection(name=COLLECTION_NAME)
        count = collection.count()
        if count == 0:
            return {
                "query": query,
                "results": [],
                "error": "The knowledge base contains no articles. Run python ingest.py.",
            }

        embeddings = get_embedding_model()
        search_query = query.strip()
        if _INSTALLATION_QUERY_PATTERN.search(search_query):
            search_query = f"{search_query} {_INSTALLATION_QUERY_EXPANSION}"
        query_embedding = embeddings.encode(
            search_query,
            batch_size=EMBEDDING_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()
        matches = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )

        documents = matches["documents"][0]
        metadatas = matches["metadatas"][0]
        distances = matches["distances"][0]
        results = [
            {
                "content": content,
                "metadata": metadata,
                "distance": distance,
            }
            for content, metadata, distance in zip(documents, metadatas, distances)
            if distance <= MAX_COSINE_DISTANCE
        ]
    return {"query": query, "results": results, "error": None}
