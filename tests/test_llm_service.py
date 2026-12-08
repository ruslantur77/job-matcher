"""Тесты LLMService: промпт, Structured Outputs, фоллбэк, ретраи, батч-обработка."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from src.config import Settings
from src.database import Database
from src.llm_service import RETRY_DELAYS, LLMService, ProcessStats
from src.models import VacancyCreate, VacancyEvaluation

RESUME_TEXT = (
    "# Аналитик данных\n\n"
    "5 лет опыта: SQL, Python (pandas), Tableau, A/B-тесты.\n"
    "Строил дашборды для маркетинга, автоматизировал отчётность."
)

CHAT_URL = "https://llm.example.com/v1/chat/completions"

LETTER = "Здравствуйте! Мой опыт полностью соответствует требованиям вакансии."
TIPS = "Добавить кейсы A/B-тестов\nУточнить опыт с Tableau"
UNSUITABLE_TIPS = "Пройти курс ML\nОписать работу с данными подробнее"


# --- Фабрики и фикстуры ---


def make_settings(**overrides) -> Settings:
    base = dict(
        llm_base_url="https://llm.example.com/v1",
        llm_api_key="test-key",
        llm_model="test-model",
        llm_concurrency=2,
        llm_custom_instructions=None,
        resume_path="resume.md",
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def resume_path(tmp_path):
    path = tmp_path / "resume.md"
    path.write_text(RESUME_TEXT, encoding="utf-8")
    return path


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "vacancies.db")
    await database.init_db()
    yield database
    await database.close()


@pytest.fixture
def make_service(db, resume_path):
    """Фабрика сервиса: mock-клиент openai и настройки с существующим resume.md."""

    def _make(client=None, settings=None) -> LLMService:
        settings = settings or make_settings(resume_path=resume_path)
        return LLMService(settings, db, client=client or MagicMock())

    return _make


def make_client() -> MagicMock:
    """AsyncOpenAI с подменёнными beta.parse и chat.completions.create (AsyncMock)."""
    client = MagicMock()
    client.beta.chat.completions.parse = AsyncMock()
    client.chat.completions.create = AsyncMock()
    return client


def parsed_completion(evaluation: VacancyEvaluation):
    """Минимальный мок ответа beta.parse: message.parsed = модель."""
    message = SimpleNamespace(parsed=evaluation, content=None, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def content_completion(text: str):
    """Минимальный мок ответа JSON-режима: message.content = строка."""
    message = SimpleNamespace(parsed=None, content=text, refusal=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def status_error(error_cls, status: int):
    """Ошибка HTTP-статуса (429, 5xx, 401, 400) в сигнатуре openai 1.x."""
    request = httpx.Request("POST", CHAT_URL)
    return error_cls("boom", response=httpx.Response(status, request=request), body=None)


def connection_error() -> openai.APIConnectionError:
    return openai.APIConnectionError(
        message="connection dropped", request=httpx.Request("POST", CHAT_URL)
    )


def suitable_evaluation(letter: str = LETTER) -> VacancyEvaluation:
    return VacancyEvaluation(
        is_suitable=True,
        match_reason="Опыт кандидата закрывает ключевые требования",
        cover_letter=letter,
        resume_tips=TIPS,
    )


def unsuitable_evaluation() -> VacancyEvaluation:
    return VacancyEvaluation(
        is_suitable=False,
        match_reason="Требуется senior-опыт с ML, которого нет в резюме",
        resume_tips=UNSUITABLE_TIPS,
    )


def vacancy_row(**overrides) -> dict:
    row = {
        "id": "111",
        "url": "https://hh.ru/vacancy/111",
        "title": "Аналитик данных",
        "employer": "ООО Ромашка",
        "salary": "от 150 000 до 200 000 ₽",
        "experience": "От 1 года до 3 лет",
        "schedule": "Удалённая работа",
        "description": "Нужен SQL, Python и визуализация дашбордов",
        "published_at": "2026-12-04T10:00:00+0300",
        "parsed_at": "2026-12-05T09:00:00+00:00",
        "is_suitable": None,
        "match_reason": None,
        "cover_letter": None,
        "resume_tips": None,
        "processed_at": None,
    }
    row.update(overrides)
    return row


async def seed_vacancies(db: Database, count: int) -> None:
    for i in range(count):
        await db.insert_vacancy(
            VacancyCreate(
                id=str(100 + i),
                url=f"https://hh.ru/vacancy/{100 + i}",
                title=f"Вакансия {i}",
                description=f"Описание {i}",
                published_at="2026-12-04T10:00:00+0300",
                parsed_at="2026-12-05T09:00:00+00:00",
            )
        )


async def fetch_all(db: Database) -> list[dict]:
    """Прямой SELECT для проверки содержимого БД (в Database нет get-by-id)."""
    cursor = await db._conn.execute("SELECT * FROM vacancies ORDER BY id")
    rows = await cursor.fetchall()
    await cursor.close()
    return [dict(row) for row in rows]


def track_sleep(monkeypatch) -> list[float]:
    """Мокает asyncio.sleep и возвращает список зафиксированных задержек."""
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return delays


# --- Промпт ---


def test_prompt_contains_resume_and_vacancy_and_default_style(make_service):
    service = make_service()

    prompt = service._build_prompt(vacancy_row(), RESUME_TEXT)

    assert "5 лет опыта: SQL, Python (pandas)" in prompt  # резюме
    assert "Аналитик данных" in prompt  # название вакансии
    assert "ООО Ромашка" in prompt
    assert "от 150 000 до 200 000 ₽" in prompt
    assert "Нужен SQL, Python и визуализация дашбордов" in prompt
    assert "официально-деловой" in prompt  # стиль по умолчанию
    assert "Дополнительные инструкции" not in prompt


def test_prompt_includes_custom_instructions(make_service, resume_path):
    settings = make_settings(
        resume_path=resume_path,
        llm_custom_instructions="Пиши дружелюбно и коротко, обращайся на «ты»",
    )
    service = make_service(settings=settings)

    prompt = service._build_prompt(vacancy_row(), RESUME_TEXT)

    assert "Дополнительные инструкции пользователя" in prompt
    assert "Пиши дружелюбно и коротко" in prompt
    assert "приоритет над стилем по умолчанию" in prompt


# --- Один запрос: parse, фоллбэк, ретраи ---


async def test_parse_success_skips_json_mode(make_service):
    evaluation = suitable_evaluation()
    client = make_client()
    client.beta.chat.completions.parse.return_value = parsed_completion(evaluation)
    service = make_service(client=client)

    result = await service.evaluate_with_retries("промпт")

    assert result is evaluation
    client.beta.chat.completions.parse.assert_awaited_once()
    kwargs = client.beta.chat.completions.parse.await_args.kwargs
    assert kwargs["model"] == "test-model"
    assert kwargs["messages"][0]["content"] == "промпт"
    assert kwargs["response_format"] is VacancyEvaluation
    client.chat.completions.create.assert_not_awaited()  # фоллбэк не понадобился


async def test_fallback_to_json_mode_is_permanent(make_service):
    client = make_client()
    client.beta.chat.completions.parse.side_effect = status_error(
        openai.BadRequestError, 400
    )
    client.chat.completions.create.return_value = content_completion(
        suitable_evaluation().model_dump_json()
    )
    service = make_service(client=client)

    result = await service.evaluate_with_retries("промпт")

    assert result is not None and result.is_suitable
    client.chat.completions.create.assert_awaited_once()
    create_kwargs = client.chat.completions.create.await_args.kwargs
    assert create_kwargs["model"] == "test-model"
    assert create_kwargs["response_format"] == {"type": "json_object"}
    assert "валидным JSON" in create_kwargs["messages"][0]["content"]

    # Второй вызов сразу идёт в JSON-режим: parse больше не дёргается
    result2 = await service.evaluate_with_retries("промпт")
    assert result2 is not None
    client.beta.chat.completions.parse.assert_awaited_once()
    assert client.chat.completions.create.await_count == 2


async def test_retry_ladder_recovers_before_exhaustion(make_service, monkeypatch):
    delays = track_sleep(monkeypatch)
    evaluation = suitable_evaluation()
    client = make_client()
    client.beta.chat.completions.parse.side_effect = [
        connection_error(),
        status_error(openai.InternalServerError, 500),
        parsed_completion(evaluation),
    ]
    service = make_service(client=client)

    result = await service.evaluate_with_retries("промпт")

    assert result is evaluation
    assert delays == [RETRY_DELAYS[0], RETRY_DELAYS[1]]  # 5 и 10 секунд
    assert client.beta.chat.completions.parse.await_count == 3


async def test_retry_exhaustion_returns_none(make_service, monkeypatch):
    delays = track_sleep(monkeypatch)
    client = make_client()
    client.beta.chat.completions.parse.side_effect = connection_error()
    service = make_service(client=client)

    result = await service.evaluate_with_retries("промпт")

    assert result is None
    assert delays == list(RETRY_DELAYS)  # 5, 10, 20, 60
    assert client.beta.chat.completions.parse.await_count == 5  # 1 первичная + 4 ретрая


async def test_non_retryable_error_fails_fast(make_service, monkeypatch):
    delays = track_sleep(monkeypatch)
    client = make_client()
    client.beta.chat.completions.parse.side_effect = status_error(
        openai.AuthenticationError, 401
    )
    service = make_service(client=client)

    with pytest.raises(openai.AuthenticationError):
        await service.evaluate_with_retries("промпт")

    assert delays == []  # 401 не ретраится
    assert client.beta.chat.completions.parse.await_count == 1


async def test_invalid_json_in_fallback_is_retried(make_service, monkeypatch):
    delays = track_sleep(monkeypatch)
    client = make_client()
    client.beta.chat.completions.parse.side_effect = status_error(
        openai.BadRequestError, 400
    )
    client.chat.completions.create.side_effect = [
        content_completion("это не json"),
        content_completion(unsuitable_evaluation().model_dump_json()),
    ]
    service = make_service(client=client)

    result = await service.evaluate_with_retries("промпт")

    assert result is not None and result.is_suitable is False
    assert result.cover_letter is None  # валидатор обнулил письмо для отклонённой
    assert delays == [RETRY_DELAYS[0]]  # одна пауза после битого JSON
    assert client.chat.completions.create.await_count == 2


# --- Батч-обработка ---


async def test_process_pending_end_to_end(make_service, db):
    await seed_vacancies(db, 3)
    client = make_client()

    async def parse_by_title(*args, **kwargs):
        prompt = kwargs["messages"][0]["content"]
        if "Название: Вакансия 1\n" in prompt:
            return parsed_completion(unsuitable_evaluation())
        return parsed_completion(suitable_evaluation())

    client.beta.chat.completions.parse.side_effect = parse_by_title
    service = make_service(client=client, settings=make_settings(llm_concurrency=1))

    progress: list[tuple[int, int]] = []

    def on_progress(done: int, total: int) -> None:
        progress.append((done, total))

    stats = await service.process_pending(on_progress=on_progress)

    assert stats == ProcessStats(total=3, processed=3, suitable=2, errors=0)
    assert progress == [(1, 3), (2, 3), (3, 3)]

    assert await db.get_unprocessed_vacancies() == []  # все обработаны
    by_id = {row["id"]: row for row in await fetch_all(db)}
    assert by_id["100"]["is_suitable"] == 1
    assert by_id["100"]["cover_letter"] == LETTER
    assert by_id["100"]["resume_tips"] == TIPS
    assert by_id["100"]["match_reason"] == "Опыт кандидата закрывает ключевые требования"
    assert by_id["100"]["processed_at"] is not None
    assert by_id["101"]["is_suitable"] == 0
    assert by_id["101"]["cover_letter"] is None  # отклонённой — письма нет
    assert by_id["101"]["resume_tips"] == UNSUITABLE_TIPS  # но советы есть
    assert by_id["101"]["processed_at"] is not None


async def test_progress_callback_can_be_async(make_service, db):
    await seed_vacancies(db, 2)
    client = make_client()
    client.beta.chat.completions.parse.side_effect = (
        lambda *args, **kwargs: parsed_completion(suitable_evaluation())
    )
    service = make_service(client=client)

    progress: list[tuple[int, int]] = []

    async def on_progress(done: int, total: int) -> None:
        await asyncio.sleep(0)
        progress.append((done, total))

    stats = await service.process_pending(on_progress=on_progress)

    assert stats.processed == 2
    assert progress == [(1, 2), (2, 2)]


async def test_semaphore_limits_concurrency(make_service, db):
    await seed_vacancies(db, 4)
    client = make_client()
    active = 0
    peak = 0

    async def slow_parse(*args, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)  # реальная пауза: задачи пересекаются
        active -= 1
        return parsed_completion(suitable_evaluation())

    client.beta.chat.completions.parse.side_effect = slow_parse
    service = make_service(client=client, settings=make_settings(llm_concurrency=2))

    stats = await service.process_pending()

    assert stats.processed == 4
    assert peak == 2  # не больше llm_concurrency одновременно, но и не по одной


async def test_llm_failure_leaves_null(make_service, db, monkeypatch):
    await seed_vacancies(db, 2)
    delays = track_sleep(monkeypatch)
    client = make_client()
    client.beta.chat.completions.parse.side_effect = connection_error()
    service = make_service(client=client)

    stats = await service.process_pending()

    assert stats.total == 2
    assert stats.processed == 0
    assert stats.errors == 2
    assert len(await db.get_unprocessed_vacancies()) == 2  # is_suitable остался NULL
    assert delays == list(RETRY_DELAYS) * 2  # каждая вакансия прошла полную лестницу
    assert client.beta.chat.completions.parse.await_count == 10  # 5 попыток × 2 вакансии


async def test_missing_resume_fails_fast(make_service, db):
    await seed_vacancies(db, 1)
    settings = make_settings(resume_path="no_such_resume_dir/missing.md")
    client = make_client()
    service = make_service(client=client, settings=settings)

    with pytest.raises(FileNotFoundError, match="Резюме не найдено"):
        await service.process_pending()

    client.beta.chat.completions.parse.assert_not_awaited()


async def test_process_pending_empty_db(make_service):
    service = make_service()

    stats = await service.process_pending()

    assert stats == ProcessStats()  # total=0, ничего не делаем, ошибок нет
