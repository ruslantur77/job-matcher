"""Pydantic-модели предметной области: вакансия и структурированный вердикт LLM."""

from pydantic import BaseModel, Field, model_validator


class VacancyCreate(BaseModel):
    """Входные данные для вставки вакансии в SQLite (схема из раздела 5 ТЗ)."""

    id: str = Field(description="ID вакансии на hh.ru, например '140178071'")
    url: str = Field(description="Ссылка на веб-страницу вакансии")
    title: str = Field(description="Название вакансии (name из API)")
    employer: str | None = Field(default=None, description="Название работодателя")
    salary: str = Field(default="Не указана", description="Отформатированная зарплата")
    experience: str | None = Field(default=None, description="Требуемый опыт (experience.name)")
    schedule: str | None = Field(default=None, description="Формат/график работы (schedule.name)")
    description: str = Field(description="Полное описание вакансии, очищенное от HTML-тегов")
    published_at: str = Field(description="Дата и время публикации (ISO 8601, как в API hh.ru)")
    parsed_at: str = Field(description="Дата и время парсинга скриптом (ISO 8601)")


class VacancyEvaluation(BaseModel):
    """Структурированный ответ LLM по одной вакансии (для Structured Outputs).

    Используется как JSON-схема в client.beta.chat.completions.parse
    и как источник значений для update_evaluation() в БД.
    """

    is_suitable: bool = Field(description="Подходит ли вакансия под резюме кандидата")
    match_reason: str = Field(
        description="Почему вакансия подходит или не подходит под резюме",
    )
    cover_letter: str | None = Field(
        default=None,
        description="Сопроводительное письмо — заполняется только если is_suitable=True",
    )
    resume_tips: str = Field(
        description="Конкретные советы по адаптации резюме под эту вакансию",
    )

    @model_validator(mode="after")
    def _cover_letter_only_when_suitable(self) -> "VacancyEvaluation":
        """Гарантирует NULL письма в БД для отклонённых вакансий (раздел 5 ТЗ)."""
        if not self.is_suitable:
            self.cover_letter = None
        return self
