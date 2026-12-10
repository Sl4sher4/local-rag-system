from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    QDRANT_PATH: str = "./qdrant_db"
    DOCS_DIR: str = "./stored_docs"
    COLLECTION_NAME: str = "lokal_dokumanlar"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    OLLAMA_NUM_CTX: int = 16384
    INSTRUCTION_FILE: str = "./instruction.txt"
    ERROR_LOG_FILE: str = "./hatalar.md"
    EMBEDDER_DEVICE: Optional[str] = None
    RERANKER_DEVICE: Optional[str] = None
    USE_FP16: bool = True
    ENABLE_QUERY_EXPANSION: bool = True
    ENABLE_OCR: bool = True
    OCR_DPI: int = 200

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
