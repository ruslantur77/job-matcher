"""LLM-сервис: оценка релевантности вакансий по резюме и генерация сопроводительных писем."""

import asyncio
import inspect
import logging
from typing import Any, Awaitable, Callable

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.database import Database
from src.models import VacancyEvaluation

logger = logging.getLogger(__name__)

# Лестница ретраев (раздел 6.2.4 ТЗ): после каждой неудачи пауза перед следующей
# попыткой. Итого: 1 первичная попытка + 4 ретрая = максимум 5 запросов на вакансию.
RETRY_DELAYS: tuple[int, ...] = (5, 10, 20, 60)

# Повтор имеет смысл для таймаутов/обрывов сети, 429, 5xx и невалидного JSON.
# Прочие ошибки (401, 400 и т.п.) не ретраятся: конфиг не починится повтором.
_RETRYABLE_ERRORS = (
    openai.APIConnectionError,   # включает APITimeoutError
    openai.RateLimitError,       # HTTP 429
    openai.InternalServerError,  # HTTP 5xx
    ValidationError,             # битый JSON в режиме json_object
)

_PROMPT_TEMPLATE = """\
Ты — опытный карьерный консультант. Сравни вакансию с резюме кандидата, вынеси \
вердикт и подготовь материалы отклика.

# Резюме кандидата
{resume}

# Вакансия
- Название: {title}
- Компания: {employer}
- Зарплата: {salary}
- Требуемый опыт: {experience}
- График: {schedule}
- Ссылка: {url}

# Описание вакансии
{description}

# Что нужно сделать
1. is_suitable — true, только если ключевые требования вакансии закрываются реальным \
опытом кандидата из резюме; при сомнениях — false.
2. match_reason — краткое объяснение вердикта: какие требования вакансии закрывает \
или не закрывает опыт кандидата.
3. resume_tips — конкретные советы, как усилить резюме или навыки под эту вакансию. \
Заполняется ВСЕГДА, и при true, и при false. 2–4 пункта, каждый с новой строки, \
без markdown-разметки.
4. cover_letter — сопроводительное письмо от имени кандидата. Стиль по умолчанию — \
официально-деловой. Письмо пишется ТОЛЬКО при is_suitable=true; при false верни null. \
150–250 слов, только факты из резюме и вакансии, ничего не выдумывай.
"""

_CUSTOM_INSTRUCTIONS_TEMPLATE = """

# Дополнительные инструкции пользователя (приоритет над стилем по умолчанию)
{custom}
Требования к структуре ответа (is_suitable, match_reason, resume_tips, cover_letter) \
остаются обязательными: они нужны для сохранения вердикта в базу.
"""

_JSON_MODE_SYSTEM = (
    "Ты — карьерный консультант. Ответь ТОЛЬКО валидным JSON без markdown-обёртки "
    'по схеме: {"is_suitable": bool, "match_reason": str, "resume_tips": str, '
    '"cover_letter": str или null (null — если is_suitable=false)}.'
)

# Коллбэк прогресса on_progress(done, total): sync или async callable.
ProgressCallback = Callable[[int, int], Awaitable[None] | None]


class ProcessStats(BaseModel):
    """Итоги LLM-обработки — для CLI-сводки в main.py (этап 4)."""

    total: int = 0
    processed: int = 0
    suitable: int = 0
    errors: int = 0


class LLMService:
    """Оценка вакансий через LLM и запись вердиктов в БД.

    Использование:
        service = LLMService(settings, db)
        stats = await service.process_pending(on_progress=print)
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        # Клиент можно подменить снаружи (тесты); по умолчанию — AsyncOpenAI на настройках.
        self._client = client or AsyncOpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
        )
        # Параллельные запросы к LLM ограничены семафором (раздел 6.2.5 ТЗ).
        self._semaphore = asyncio.Semaphore(settings.llm_concurrency)
        # Все записи вердиктов сериализуются одним lock (раздел 6.2.6 ТЗ);
        # Database дополнительно страхуется собственным lock внутри update_evaluation.
        self._write_lock = asyncio.Lock()
        # После первой ошибки «response_format не поддерживается» все дальнейшие
        # вызовы сразу идут через JSON-режим: повторные 400 на parse бесполезны.
        self._use_json_fallback = False
        self._resume: str | None = None

    # --- Резюме и промпт ---

    def _load_resume(self) -> str:
        """Читает resume.md один раз на жизнь сервиса (раздел 6.2.2 ТЗ)."""
        if self._resume is None:
            path = self.settings.resume_path
            if not path.is_file():
                raise FileNotFoundError(f"Резюме не найдено: {path.resolve()}")
            self._resume = path.read_text(encoding="utf-8")
        return self._resume

    def _build_prompt(self, vacancy: dict[str, Any], resume: str) -> str:
        """Промпт: вакансия против резюме + необязательные пользовательские инструкции."""
        prompt = _PROMPT_TEMPLATE.format(
            resume=resume,
            title=vacancy.get("title") or "",
            employer=vacancy.get("employer") or "не указана",
            salary=vacancy.get("salary") or "Не указана",
            experience=vacancy.get("experience") or "не указан",
            schedule=vacancy.get("schedule") or "не указан",
            url=vacancy.get("url") or "",
            description=vacancy.get("description") or "",
        )
        custom = (self.settings.llm_custom_instructions or "").strip()
        if custom:
            prompt += _CUSTOM_INSTRUCTIONS_TEMPLATE.format(custom=custom)
        return prompt

    # --- Один запрос к LLM ---

    async def _evaluate_parse(self, prompt: str) -> VacancyEvaluation:
        """Основной путь: Structured Outputs через beta.chat.completions.parse."""
        completion = await self._client.beta.chat.completions.parse(
            model=self.settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            response_format=VacancyEvaluation,
        )
        message = completion.choices[0].message
        if message.parsed is None:
            raise ValueError("LLM вернул отказ (refusal) или ответ без разбора")
        return message.parsed

    async def _evaluate_json_mode(self, prompt: str) -> VacancyEvaluation:
        """Фоллбэк: JSON-режим + валидация VacancyEvaluation.model_validate_json()."""
        completion = await self._client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": _JSON_MODE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        if not content:
            raise ValueError("LLM вернул пустой ответ в JSON-режиме")
        return VacancyEvaluation.model_validate_json(content)

    async def _evaluate_once(self, prompt: str) -> VacancyEvaluation:
        """parse с автоматическим переключением на JSON-режим (раздел 6.2.3 ТЗ)."""
        if self._use_json_fallback:
            return await self._evaluate_json_mode(prompt)
        try:
            return await self._evaluate_parse(prompt)
        except openai.BadRequestError as error:
            logger.warning(
                "Провайдер не поддерживает beta.parse (%s) — переключаюсь на JSON-режим",
                error,
            )
            self._use_json_fallback = True
            return await self._evaluate_json_mode(prompt)

    async def evaluate_with_retries(self, prompt: str) -> VacancyEvaluation | None:
        """Один промпт с лестницей ретраев; после исчерпания — None (is_suitable остаётся NULL).

        Не-ретраибельные ошибки (401, refusal и т.п.) пробрасываются наверх —
        их ловит _process_one и учитывает как сбой конкретной вакансии.
        """
        attempts = len(RETRY_DELAYS) + 1
        for attempt in range(1, attempts + 1):
            try:
                return await self._evaluate_once(prompt)
            except _RETRYABLE_ERRORS as error:
                if attempt == attempts:
                    logger.error(
                        "LLM не ответил после %d попыток (%s: %s) — is_suitable остаётся NULL",
                        attempts,
                        type(error).__name__,
                        error,
                    )
                    return None
                delay = RETRY_DELAYS[attempt - 1]
                logger.warning(
                    "Попытка %d/%d не удалась (%s: %s), повтор через %d с",
                    attempt,
                    attempts,
                    type(error).__name__,
                    error,
                    delay,
                )
                await asyncio.sleep(delay)

    # --- Батч-обработка (раздел 6.2.5–6.2.6 ТЗ) ---

    @staticmethod
    async def _notify_progress(
        on_progress: ProgressCallback | None, done: int, total: int
    ) -> None:
        """Вызывает коллбэк прогресса; async-коллбэк ожидается, sync — нет."""
        if on_progress is None:
            return
        result = on_progress(done, total)
        if inspect.isawaitable(result):
            await result

    async def _process_one(
        self,
        vacancy: dict[str, Any],
        resume: str,
        stats: ProcessStats,
    ) -> None:
        """Оценивает одну вакансию и записывает вердикт; сбой не прерывает батч."""
        vacancy_id = str(vacancy["id"])
        try:
            prompt = self._build_prompt(vacancy, resume)
            async with self._semaphore:
                evaluation = await self.evaluate_with_retries(prompt)
        except Exception:
            logger.exception(
                "Вакансия %s: ошибка при обращении к LLM — is_suitable остаётся NULL",
                vacancy_id,
            )
            stats.errors += 1
            return
        if evaluation is None:
            logger.error(
                "Вакансия %s: вердикт не получен после всех ретраев — is_suitable остаётся NULL",
                vacancy_id,
            )
            stats.errors += 1
            return
        try:
            async with self._write_lock:
                updated = await self.db.update_evaluation(vacancy_id, evaluation)
        except Exception:
            logger.exception("Вакансия %s: не удалось записать вердикт в БД", vacancy_id)
            stats.errors += 1
            return
        if not updated:
            logger.warning("Вакансия %s: строка не найдена при записи вердикта", vacancy_id)
            stats.errors += 1
            return
        stats.processed += 1
        if evaluation.is_suitable:
            stats.suitable += 1

    async def process_pending(
        self,
        on_progress: ProgressCallback | None = None,
    ) -> ProcessStats:
        """Оценивает все вакансии с is_suitable IS NULL из БД.

        Запросы к LLM идут параллельно с ограничением llm_concurrency
        (asyncio.Semaphore), записи в SQLite сериализуются asyncio.Lock.
        Коллбэк on_progress(done, total) вызывается после завершения каждой
        вакансии (успешной или сбойной) и может быть sync или async.

        Бросает FileNotFoundError, если resume_path не существует.
        """
        resume = self._load_resume()
        rows = await self.db.get_unprocessed_vacancies()
        stats = ProcessStats(total=len(rows))

        async def worker(row: dict[str, Any]) -> None:
            await self._process_one(row, resume, stats)
            done = stats.processed + stats.errors
            await self._notify_progress(on_progress, done, stats.total)

        if rows:
            await asyncio.gather(*(worker(row) for row in rows))
        return stats
