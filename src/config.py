"""Конфигурация пайплайна: все параметры читаются из .env / переменных окружения."""

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки приложения (раздел 4 ТЗ).

    Имена переменных окружения регистронезависимы и совпадают с полями
    (LLM_MODEL -> llm_model и т.д.). Значения можно переопределить и
    напрямую через переменные окружения — они приоритетнее .env.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM ---
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_concurrency: int = Field(default=3, ge=1)
    llm_custom_instructions: str | None = None

    # --- API hh.ru ---
    hh_api_token: str | None = None
    hh_user_agent: str = "HH-Vacancy-Matcher/1.0 (contact@example.com)"
    hh_search_text: str = "Аналитик данных"
    hh_area: str | None = None
    hh_schedule: str | None = None
    hh_experience: str | None = None
    # У API hh.ru параметр period ограничен 30 днями
    hh_period_days: int = Field(default=3, ge=1, le=30)
    hh_target_new_vacancies: int = Field(default=20, ge=1)

    # --- Пути ---
    resume_path: Path = Path("resume.md")
    db_path: Path = Path("data/vacancies.db")

    @field_validator(
        "hh_area",
        "hh_schedule",
        "hh_experience",
        "hh_api_token",
        "llm_custom_instructions",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Пустая строка в .env означает «параметр не задан» (раздел 4 ТЗ)."""
        if isinstance(value, str) and not value.strip():
            return None
        return value


def get_settings() -> Settings:
    """Возвращает свежий экземпляр настроек (без кэша — удобно в тестах)."""
    return Settings()
