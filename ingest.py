import re
from pathlib import Path
from typing import Any

import chromadb
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_BATCH_SIZE,
    PROJECT_ROOT,
    get_embedding_model,
)

KB_PATH = PROJECT_ROOT / "data" / "it_support_kb.txt"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def _article_source(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def load_knowledge_documents(kb_path: Path = KB_PATH) -> list[Document]:
    source = _article_source(kb_path)
    loaded_text = TextLoader(str(kb_path), encoding="utf-8").load()[0].page_content
    article_blocks = re.split(r"(?m)^\s*---\s*$", loaded_text)
    documents: list[Document] = []
    seen_ids: set[str] = set()

    for block in article_blocks:
        kb_id_match = re.search(r"^KB ID:\s*(\S+)\s*$", block, re.MULTILINE)
        if not kb_id_match:
            continue

        kb_id = kb_id_match.group(1)
        if kb_id in seen_ids:
            raise ValueError(f"Duplicate KB ID found: {kb_id}")
        seen_ids.add(kb_id)

        category_match = re.search(r"^Category:\s*(.+?)\s*$", block, re.MULTILINE)
        title_match = re.search(r"^Title:\s*(.+?)\s*$", block, re.MULTILINE)
        if not category_match or not title_match:
            raise ValueError(f"{kb_id} must include a category and title.")

        for heading in ("Symptoms", "Resolution Steps", "Escalation Criteria"):
            if not re.search(rf"^{re.escape(heading)}:\s*$", block, re.MULTILINE):
                raise ValueError(f"{kb_id} is missing the {heading} section.")

        documents.append(
            Document(
                page_content=block.strip(),
                metadata={
                    "kb_id": kb_id,
                    "category": category_match.group(1).strip(),
                    "title": title_match.group(1).strip(),
                    "source": source,
                },
            )
        )

    return documents


def chunk_knowledge_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks: list[Document] = []
    for document in documents:
        article_chunks = (
            splitter.split_documents([document])
            if len(document.page_content) > CHUNK_SIZE
            else [document]
        )
        for chunk_index, chunk in enumerate(article_chunks):
            chunks.append(
                Document(
                    page_content=chunk.page_content,
                    metadata={**chunk.metadata, "chunk_index": chunk_index},
                )
            )
    return chunks


def _document_id(document: Document) -> str:
    return f"{document.metadata['kb_id']}-{document.metadata['chunk_index']:04d}"


def ingest_knowledge_base(
    kb_path: Path = KB_PATH,
    chroma_path: Path = CHROMA_PATH,
    embedding_model: Any | None = None,
) -> dict[str, int]:
    documents = chunk_knowledge_documents(load_knowledge_documents(kb_path))
    with chromadb.PersistentClient(path=str(chroma_path)) as client:
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        if collection.metadata.get("hnsw:space") != "cosine":
            raise ValueError(
                f"Collection {COLLECTION_NAME!r} must use cosine distance. "
                "Remove the existing collection and ingest again."
            )

        existing = collection.get(include=["documents", "metadatas"])
        existing_documents = dict(zip(existing["ids"], existing["documents"] or []))
        existing_metadatas = dict(zip(existing["ids"], existing["metadatas"] or []))
        desired_ids: set[str] = set()
        to_embed: list[tuple[str, Document]] = []
        metadata_only_updates: list[tuple[str, dict[str, Any]]] = []
        added = 0
        updated = 0
        unchanged = 0

        for document in documents:
            document_id = _document_id(document)
            desired_ids.add(document_id)
            old_content = existing_documents.get(document_id)
            old_metadata = existing_metadatas.get(document_id)
            if old_content is None:
                added += 1
                to_embed.append((document_id, document))
            elif old_content != document.page_content:
                updated += 1
                to_embed.append((document_id, document))
            elif old_metadata != document.metadata:
                updated += 1
                metadata_only_updates.append((document_id, document.metadata))
            else:
                unchanged += 1

        if to_embed:
            model = embedding_model or get_embedding_model()
            texts = [document.page_content for _, document in to_embed]
            vectors = model.encode(
                texts,
                batch_size=EMBEDDING_BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).tolist()
            if len(vectors) != len(to_embed):
                raise RuntimeError("Embedding model returned an unexpected number of vectors.")
            collection.upsert(
                ids=[document_id for document_id, _ in to_embed],
                documents=texts,
                embeddings=vectors,
                metadatas=[document.metadata for _, document in to_embed],
            )

        if metadata_only_updates:
            collection.update(
                ids=[document_id for document_id, _ in metadata_only_updates],
                metadatas=[metadata for _, metadata in metadata_only_updates],
            )

        removed_ids = set(existing["ids"]) - desired_ids
        if removed_ids:
            collection.delete(ids=sorted(removed_ids))

        return {
            "articles": len({document.metadata["kb_id"] for document in documents}),
            "chunks": len(documents),
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "removed": len(removed_ids),
            "embedded": len(to_embed),
        }


def main() -> None:
    stats = ingest_knowledge_base()
    print(
        "Ingestion complete: "
        + ", ".join(f"{name}={value}" for name, value in stats.items())
    )


if __name__ == "__main__":
    main()
