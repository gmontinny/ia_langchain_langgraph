"""Qdrant vector store repository for protocol RAG with idempotent ingestion."""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

from dengue_ai.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _deterministic_uuid(text: str, source: str) -> str:
    """Generate a stable UUIDv5-like string so repeated ingestions upsert instead of duplicating."""
    digest = hashlib.sha256(f"{source}::{text}".encode()).hexdigest()
    return str(uuid.UUID(digest[:32]))


class QdrantVectorRepository:
    """Encapsulates Qdrant collection lifecycle, indexing, and filtered semantic retrieval."""

    def __init__(
        self,
        settings: Settings | None = None,
        embeddings: Embeddings | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._embeddings = embeddings
        self._client = client or QdrantClient(
            url=self._settings.qdrant_url,
            timeout=15.0,
            check_compatibility=False,
        )
        self._collection = self._settings.qdrant_collection

    @property
    def embeddings(self) -> Embeddings:
        if self._embeddings is None:
            from dengue_ai.infrastructure.llm_factory import build_embeddings

            self._embeddings = build_embeddings(self._settings)
        return self._embeddings

    def health_check(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Qdrant indisponível: %s", exc)
            return False

    def ensure_collection(self, vector_size: int) -> None:
        """Create the collection with cosine similarity if it does not exist."""
        existing = {c.name for c in self._client.get_collections().collections}
        if self._collection not in existing:
            logger.info(
                "Criando coleção Qdrant '%s' (dim=%d, COSINE)",
                self._collection,
                vector_size,
            )
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def upsert_documents(self, documents: list[Document]) -> int:
        """Embed documents (using GPU when available) and upsert idempotently into Qdrant."""
        if not documents:
            return 0

        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings.embed_documents(texts)
        self.ensure_collection(vector_size=len(vectors[0]))

        points: list[models.PointStruct] = []
        for doc, vec in zip(documents, vectors, strict=True):
            source = str(doc.metadata.get("source", "unknown"))
            point_id = _deterministic_uuid(doc.page_content, source)
            payload: dict[str, Any] = {
                "page_content": doc.page_content,
                "metadata": doc.metadata,
            }
            points.append(models.PointStruct(id=point_id, vector=vec, payload=payload))

        self._client.upsert(collection_name=self._collection, points=points, wait=True)
        logger.info("Upsert de %d chunks concluído na coleção '%s'.", len(points), self._collection)
        return len(points)

    def search(
        self,
        query: str,
        top_k: int = 4,
        category: str | None = None,
    ) -> list[Document]:
        """Semantic search returning LangChain Documents with similarity scores."""
        query_vector = self.embeddings.embed_query(query)
        query_filter: models.Filter | None = None
        if category:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.category",
                        match=models.MatchValue(value=category),
                    )
                ]
            )

        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[Document] = []
        for hit in response.points:
            payload = hit.payload or {}
            metadata = dict(payload.get("metadata", {}))
            metadata["score"] = round(float(hit.score), 4)
            results.append(
                Document(
                    page_content=str(payload.get("page_content", "")),
                    metadata=metadata,
                )
            )
        return results
