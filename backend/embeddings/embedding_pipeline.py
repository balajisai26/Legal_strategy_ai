"""
embedding_pipeline.py — Vector Embedding Generation & Storage
=============================================================
MODULE: Semantic Search Foundation

CONCEPT:
  Sentence Transformers encode text into dense vectors (384-dim).
  These vectors capture semantic meaning so that:
  - "theft with weak evidence" ≈ "IPC 379 no recovery"
  - "dying declaration as evidence" ≈ "statement before death"

  FAISS (Facebook AI Similarity Search) provides O(log n) approximate
  nearest neighbor search over thousands of case vectors.

  ChromaDB is an alternative with built-in persistence and metadata
  filtering — useful for filtered semantic search.

PIPELINE:
  Case Text → SentenceTransformer → 384-dim vector
           → FAISS IndexFlatIP (or ChromaDB)
           → Similarity Search → Top-K case IDs

OPTIMIZATION:
  - Batch encoding (process all cases at once, ~10x faster)
  - Normalized vectors + inner product = cosine similarity
  - Index saved to disk, loaded once at startup
"""

from sentence_transformers import SentenceTransformer
import json
import numpy as np
import faiss
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from loguru import logger
from backend.core.config import settings
from backend.core.models import LegalCaseRecord

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


# ─────────────────────────────────────────────
# Embedding Model (singleton, loaded once)
# ─────────────────────────────────────────────

class EmbeddingModel:
    """
    Singleton wrapper around SentenceTransformer.
    Loaded once at startup to avoid repeated disk I/O.
    """
    _instance: Optional["EmbeddingModel"] = None
    _model: Optional[SentenceTransformer] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def load(self):
        """Load the sentence transformer model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {settings.embedding_model}")
            self._model = SentenceTransformer(settings.embedding_model, device="cpu")
            logger.info("Embedding model loaded.")
        return self._model

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of texts to normalized embedding vectors.

        Args:
            texts: List of text strings to encode
            batch_size: Texts per batch (tune to GPU/CPU RAM)
            normalize: L2-normalize for cosine similarity via dot product

        Returns:
            np.ndarray of shape (len(texts), embedding_dim), float32
        """
        model = self.load()
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 10,
            convert_to_numpy=True,
        )
        if normalize:
            # L2 normalize each vector so dot product = cosine similarity
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)  # avoid div by zero
            embeddings = embeddings / norms
        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single text to a normalized vector."""
        return self.encode([text])[0]


# ─────────────────────────────────────────────
# FAISS Vector Store
# ─────────────────────────────────────────────

class FAISSVectorStore:
    """
    FAISS-backed vector store for fast approximate nearest neighbor search.

    Uses IndexFlatIP (inner product) which equals cosine similarity
    when vectors are L2-normalized.

    Stores:
        - FAISS index (binary)
        - Metadata dict {faiss_idx → case metadata}
        - case_id → faiss_idx mapping
    """

    def __init__(self):
        self.index: Optional[faiss.Index] = None
        self.metadata: Dict[int, Dict] = {}       # faiss_id → case info
        self.case_id_map: Dict[str, int] = {}      # case_id → faiss_id
        self.index_path = Path(settings.faiss_index_path)
        self.meta_path = self.index_path.with_suffix(".pkl")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

    def build(self, records: List[LegalCaseRecord], embeddings: np.ndarray):
        """
        Build FAISS index from case records and their embeddings.

        Args:
            records: List of LegalCaseRecord objects
            embeddings: np.ndarray of shape (n_records, dim)
        """
        dim = embeddings.shape[1]
        # IndexFlatIP = exact inner product (cosine after L2 norm)
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # Build metadata lookup
        for i, record in enumerate(records):
            self.metadata[i] = {
                "case_id": record.case_id,
                "case_name": record.case_name,
                "strategy": record.strategy,
                "court": record.court,
                "year": record.year,
                "outcome": record.outcome,
                "evidence_strength": record.evidence_strength,
                "case_type": record.case_type,
            }
            self.case_id_map[record.case_id] = i

        logger.info(f"FAISS index built with {self.index.ntotal} vectors (dim={dim}).")

    def save(self):
        """Persist index and metadata to disk."""
        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump({"metadata": self.metadata, "case_id_map": self.case_id_map}, f)
        logger.info(f"FAISS index saved: {self.index_path}")

    def load(self) -> bool:
        """Load index from disk. Returns True if successful."""
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, "rb") as f:
                data = pickle.load(f)
            self.metadata = data["metadata"]
            self.case_id_map = data["case_id_map"]
            logger.info(f"FAISS index loaded: {self.index.ntotal} vectors.")
            return True
        logger.warning("No FAISS index found on disk.")
        return False

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.3,
    ) -> List[Dict]:
        """
        Search for top-k most similar cases.

        Args:
            query_vector: 1D normalized embedding vector
            top_k: Number of results to return
            threshold: Minimum similarity score to include

        Returns:
            List of dicts with case metadata + similarity_score
        """
        if self.index is None or self.index.ntotal == 0:
            logger.error("FAISS index not initialized.")
            return []

        query = query_vector.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if float(score) < threshold:
                continue
            meta = self.metadata.get(int(idx), {})
            results.append({
                **meta,
                "similarity_score": float(score),
                "faiss_idx": int(idx),
            })

        logger.debug(f"FAISS search: {len(results)} results above threshold {threshold}.")
        return results


# ─────────────────────────────────────────────
# ChromaDB Vector Store (alternative)
# ─────────────────────────────────────────────

class ChromaVectorStore:
    """
    ChromaDB-backed vector store with built-in persistence
    and metadata filtering capabilities.

    Useful when you need to filter by case_type or year
    before doing similarity search.
    """

    def __init__(self):
        if not CHROMA_AVAILABLE:
            raise ImportError("chromadb not installed. Run: pip install chromadb")
        persist_dir = settings.chroma_persist_dir
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name="legal_cases",
            metadata={"hnsw:space": "cosine"},
        )

    def build(self, records: List[LegalCaseRecord], embeddings: np.ndarray):
        """Add documents and embeddings to ChromaDB collection."""
        ids = [r.case_id for r in records]
        documents = [r.to_embedding_text() for r in records]
        metadatas = [
            {
                "case_name": r.case_name,
                "strategy": r.strategy,
                "court": r.court,
                "year": r.year,
                "outcome": r.outcome,
                "evidence_strength": r.evidence_strength,
                "case_type": r.case_type,
            }
            for r in records
        ]
        emb_list = embeddings.tolist()

        # Upsert to ChromaDB (handles re-ingestion gracefully)
        self.collection.upsert(
            ids=ids,
            embeddings=emb_list,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info(f"ChromaDB collection built with {len(ids)} cases.")

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Search ChromaDB with optional metadata filter.

        Args:
            query_vector: 1D embedding vector
            top_k: Number of results
            where: Optional ChromaDB where clause, e.g. {"case_type": "theft"}

        Returns:
            List of result dicts
        """
        query_kwargs = {
            "query_embeddings": [query_vector.tolist()],
            "n_results": min(top_k, self.collection.count()),
            "include": ["metadatas", "distances", "documents"],
        }
        if where:
            query_kwargs["where"] = where

        results = self.collection.query(**query_kwargs)

        formatted = []
        for i, (meta, dist) in enumerate(
            zip(results["metadatas"][0], results["distances"][0])
        ):
            formatted.append({
                **meta,
                "case_id": results["ids"][0][i],
                "similarity_score": float(1 - dist),  # cosine dist → similarity
            })
        return formatted


# ─────────────────────────────────────────────
# EmbeddingPipeline — Main orchestrator
# ─────────────────────────────────────────────

class EmbeddingPipeline:
    """
    Orchestrates the full embedding pipeline:
    1. Load dataset
    2. Generate embeddings for all cases
    3. Build and save vector store
    4. Provide search interface

    Used at startup (if index not cached) and for new case retrieval.
    """

    def __init__(self):
        self.model = EmbeddingModel()
        self.store_type = settings.vector_store_type.lower()
        if self.store_type == "chroma":
            self.store = ChromaVectorStore()
        else:
            self.store = FAISSVectorStore()
        self._initialized = False

    def initialize(self, dataset_path: Optional[str] = None) -> bool:
        """
        Initialize pipeline: load index from disk or build from dataset.

        Returns:
            True if initialized successfully
        """
        dataset_path = dataset_path or settings.dataset_path

        # Try loading cached index first (FAISS only)
        if self.store_type == "faiss":
            if self.store.load():
                self._initialized = True
                return True

        # Build from dataset
        try:
            records = self._load_dataset(dataset_path)
            texts = [r.to_embedding_text() for r in records]
            logger.info(f"Encoding {len(texts)} legal cases...")
            embeddings = self.model.encode(texts)
            self.store.build(records, embeddings)
            if self.store_type == "faiss":
                self.store.save()
            self._initialized = True
            logger.info("Embedding pipeline initialized.")
            return True
        except Exception as e:
            logger.error(f"Embedding pipeline initialization failed: {e}")
            return False

    def _load_dataset(self, path: str) -> List[LegalCaseRecord]:
        """Load and parse legal dataset into LegalCaseRecord objects."""
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        records = []
        for item in raw:
            try:
                records.append(LegalCaseRecord(**item))
            except Exception as e:
                logger.warning(f"Skipping malformed record {item.get('case_id')}: {e}")
        logger.info(f"Dataset loaded: {len(records)} valid records.")
        return records

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Encode query text and search vector store.

        Args:
            query_text: Natural language case description
            top_k: Number of similar cases to return
            threshold: Optional custom similarity threshold override

        Returns:
            List of similar case dicts with similarity_score
        """
        if not self._initialized:
            logger.warning("Pipeline not initialized; attempting init.")
            self.initialize()

        query_vec = self.model.encode_single(query_text)

        if self.store_type == "chroma":
            return self.store.search(query_vec, top_k=top_k)
        else:
            search_threshold = threshold if threshold is not None else settings.similarity_threshold
            return self.store.search(
                query_vec,
                top_k=top_k,
                threshold=search_threshold,
            )


# Singleton for FastAPI app lifecycle
embedding_pipeline = EmbeddingPipeline()
