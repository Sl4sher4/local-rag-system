from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    QDRANT_PATH: str = "./qdrant_db"
    DOCS_DIR: str = "./stored_docs"
    COLLECTION_NAME: str = "lokal_dokumanlar"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    OLLAMA_MODEL: str = "qwen2.5:7b"
    VISION_MODEL: str = "qwen3-vl:4b-instruct"
    ROUTER_MODEL: Optional[str] = None
    OLLAMA_NUM_CTX: int = 16384
    INSTRUCTION_FILE: str = "./instruction.txt"
    RELATION_INSTRUCTION_FILE: str = "./relation_instruction.txt"
    VISION_INSTRUCTION_FILE: str = "./vision_instruction.txt"
    STUDY_NOTES_INSTRUCTION_FILE: str = "./study_notes_instruction.txt"
    ERROR_LOG_FILE: str = "./hatalar.md"
    DATABASE_URL: Optional[str] = None
    POSTGRES_DATA_DIR: str = "./postgres_db"
    AUTO_SEED_COMPANY_DB: bool = True
    EMBEDDER_DEVICE: Optional[str] = None
    RERANKER_DEVICE: Optional[str] = None
    USE_FP16: bool = True
    ENABLE_QUERY_EXPANSION: bool = True
    ENABLE_OCR: bool = True
    OCR_DPI: int = 200
    ENABLE_SEMANTIC_CACHE: bool = True
    SEMANTIC_CACHE_THRESHOLD: float = 0.96
    SEMANTIC_CACHE_MAX_SIZE: int = 250
    VRAM_AUTO_SWAP: bool = True
    OLLAMA_KEEP_ALIVE: str = "15m"
    VISION_KEEP_ALIVE: str = "45s"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
