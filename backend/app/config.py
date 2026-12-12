from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    app_name: str = "VICHARA"
    app_env: str = "development"
    debug: bool = True
    database_url: str = "sqlite:///./vichara.db"
    upload_dir: str = "storage/uploads"
    extracted_dir: str = "storage/extracted"
    model_dir: str = "../storage/checkpoints"
    faiss_index_dir: str = "storage/indexes"
    experiment_results_dir: str = "../storage/experiment_results"
    dataset_audit_path: str = "../ml/data/external/IL-TUR/audit.json"
    prediction_model: str = "cjpe_strong_best"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = ""
    device: str = "auto"
    random_seed: int = 42
    chunk_size: int = 450
    chunk_overlap: int = 70
    retrieval_top_k: int = 50
    reranker_top_k: int = 10
    llm_provider: str = "local"
    llm_model: str = ""
    max_upload_size_mb: int = 50
    ocr_enabled: bool = True


settings = Settings()

for directory in (settings.upload_dir, settings.extracted_dir, settings.model_dir, settings.faiss_index_dir):
    Path(directory).mkdir(parents=True, exist_ok=True)
