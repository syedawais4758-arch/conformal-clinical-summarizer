from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="CCS_", extra="ignore")

    base_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    adapter_dir: str = "artifacts/nli-lora"
    registry_dir: str = "artifacts/registry"
    calibration_path: str = "artifacts/calibration.json"
    summarizer: str = "hf"                       # hf | claude
    summarizer_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    eager_load: bool = True
    default_alpha: float = 0.05


@lru_cache
def get_settings() -> Settings:
    return Settings()
