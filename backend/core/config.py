"""
config.py — Central Configuration for Legal Strategy AI
=========================================================
Loads all environment variables and provides typed settings
via Pydantic BaseSettings. All modules import from here.
"""

from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Typed settings loaded from .env file."""

    # --- Neo4j ---
    neo4j_uri: str = Field("bolt://localhost:7687", env="NEO4J_URI")
    neo4j_user: str = Field("neo4j", env="NEO4J_USER")
    neo4j_password: str = Field("legalai2024", env="NEO4J_PASSWORD")

    # --- FastAPI ---
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    api_debug: bool = Field(True, env="API_DEBUG")
    api_secret_key: str = Field("dev-secret-key", env="API_SECRET_KEY")

    # --- Embedding ---
    embedding_model: str = Field(
        "sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL"
    )
    embedding_dim: int = Field(384, env="EMBEDDING_DIM")

    # --- Vector Store ---
    vector_store_type: str = Field("faiss", env="VECTOR_STORE_TYPE")
    faiss_index_path: str = Field(
        str(BASE_DIR / "data/embeddings/legal_faiss.index"),
        env="FAISS_INDEX_PATH",
    )
    chroma_persist_dir: str = Field(
        str(BASE_DIR / "data/embeddings/chroma_db"),
        env="CHROMA_PERSIST_DIR",
    )

    # --- Data ---
    dataset_path: str = Field(
        str(BASE_DIR / "data/raw/indian_legal_dataset.json"),
        env="DATASET_PATH",
    )

    # --- Logging ---
    log_level: str = Field("INFO", env="LOG_LEVEL")
    log_path: str = Field(str(BASE_DIR / "logs/legal_ai.log"), env="LOG_PATH")

    # --- Retrieval ---
    top_k_retrieval: int = Field(5, env="TOP_K_RETRIEVAL")
    top_k_graph: int = Field(3, env="TOP_K_GRAPH")
    similarity_threshold: float = Field(0.35, env="SIMILARITY_THRESHOLD")

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"
        extra = "ignore"


# Singleton settings instance
settings = Settings()
