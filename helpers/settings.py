from __future__ import annotations
from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # general
    APP_NAME: str = "PeopleThrive"
    ENVIRONMENT: Literal["local", "staging", "production"] = "local"
    LOG_LEVEL: str = "INFO"

    # generation specs
    GENERATION_PROVIDER: str = "GOOGLE"
    GENERATION_MODEL_NAME: str = "gemini-3.5-flash-lite"
    GENERATION_DEFAULT_MAX_TOKENS: int= 1500
    GENERATION_DEFAULT_TEMPERATURE: float = 0.1

    # embedding specs (used by rag/ - Member 2)
    EMBEDDING_PROVIDER: str = "GOOGLE"
    EMBEDDING_MODEL_NAME: str = "gemini-embedding-001"

    # vector database / retrieval (used by rag/ - Member 2)
    CHROMA_PERSIST_DIR: str = "rag/chroma_db"      # relative paths are resolved from the repo root
    CHROMA_COLLECTION_NAME: str = "hr_documents"
    RAG_CHUNK_SIZE: int = 900
    RAG_CHUNK_OVERLAP: int = 150
    RAG_TOP_K: int = 4
    RAG_MIN_SCORE: float = 0.55                   # cosine similarity below this = "not relevant"

    # graph database (used by knowledge_graph/ mirna)
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str | None = None            

    # LLM Providers API keys
    GOOGLE_API_KEY: str | None = None

    @property
    def is_local(self) -> bool:
        return self.ENVIRONMENT == "local"

@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
