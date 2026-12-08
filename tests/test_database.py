"""Тесты слоя БД: инициализация, вставка, дедупликация, выборка, обновление."""

import asyncio

import aiosqlite
import pytest

from src.database import Database
from src.models import VacancyCreate, VacancyEvaluation


def make_vacancy(vacancy_id: str = "140178071", **overrides) -> VacancyCreate:
    """Фабрика тестовых вакансий: дефолтные поля + переопределения."""
    data = dict(
        id=vacancy_id,
        url=f"https://hh.ru/vacancy/{vacancy_id}",
        title="Аналитик данных",
        employer="ООО «Ромашка»",
        salary="от 150 000 до 200 000 ₽",
        experience="От 1 года до 3 лет",
        schedule="Удалённая работа",
        description="Знание SQL и Python.\nПостроение дашбордов.",
        published_at="2026-12-04T10:00:00+0300",
        parsed_at="2026-12-05T09:00:00+00:00",
    )
    data.update(overrides)
    return VacancyCreate(**data)


@pytest.fixture
async def db(tmp_path):
    """БД во временной директории, живёт на время одного теста."""
    database = Database(tmp_path / "nested" / "vacancies.db")
    await database.init_db()
    yield database
    await database.close()


async def test_init_db_creates_directory_and_table(tmp_path):
    db_path = tmp_path / "nested" / "vacancies.db"
    assert not db_path.parent.exists()

    db = Database(db_path)
    await db.init_db()
    try:
        assert db_path.parent.exists()  # директория создана автоматически
        async with aiosqlite.connect(db_path) as check_conn:
            async with check_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'vacancies'"
            ) as cursor:
                assert await cursor.fetchone() is not None
    finally:
        await db.close()


async def test_vacancy_exists(db):
    assert await db.vacancy_exists("140178071") is False
    await db.insert_vacancy(make_vacancy("140178071"))
    assert await db.vacancy_exists("140178071") is True


async def test_insert_and_get_unprocessed(db):
    vacancy = make_vacancy()
    assert await db.insert_vacancy(vacancy) is True

    rows = await db.get_unprocessed_vacancies()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == vacancy.id
    assert row["title"] == vacancy.title
    assert row["employer"] == vacancy.employer
    assert row["salary"] == vacancy.salary
    assert row["description"] == vacancy.description
    assert row["published_at"] == vacancy.published_at
    assert row["is_suitable"] is None
    assert row["match_reason"] is None
    assert row["cover_letter"] is None
    assert row["resume_tips"] is None
    assert row["processed_at"] is None


async def test_insert_defaults_and_optional_nulls(db):
    minimal = VacancyCreate(
        id="42",
        url="https://hh.ru/vacancy/42",
        title="SQL-аналитик",
        description="Запись без опциональных полей",
        published_at="2026-12-04T12:00:00+0300",
        parsed_at="2026-12-05T09:00:00+00:00",
    )
    assert await db.insert_vacancy(minimal) is True
    row = (await db.get_unprocessed_vacancies())[0]
    assert row["employer"] is None
    assert row["salary"] == "Не указана"
    assert row["experience"] is None
    assert row["schedule"] is None


async def test_duplicate_insert_is_skipped(db):
    assert await db.insert_vacancy(make_vacancy("42")) is True
    assert await db.insert_vacancy(make_vacancy("42")) is False
    assert len(await db.get_unprocessed_vacancies()) == 1


async def test_concurrent_inserts_are_serialized(db):
    vacancies = [make_vacancy(str(i)) for i in range(1, 6)]
    results = await asyncio.gather(*(db.insert_vacancy(v) for v in vacancies))
    assert results == [True] * 5
    assert len(await db.get_unprocessed_vacancies()) == 5


async def test_get_unprocessed_empty_db(db):
    assert await db.get_unprocessed_vacancies() == []


async def test_update_evaluation_persists_fields(db):
    await db.insert_vacancy(make_vacancy("7"))
    evaluation = VacancyEvaluation(
        is_suitable=True,
        match_reason="Опыт с Python и SQL совпадает с требованиями",
        cover_letter="Здравствуйте! Мой опыт...",
        resume_tips="Подчеркните опыт с A/B-тестами.",
    )
    assert await db.update_evaluation("7", evaluation) is True
    assert await db.get_unprocessed_vacancies() == []  # вакансия обработана

    async with db._conn.execute("SELECT * FROM vacancies WHERE id = '7'") as cursor:
        row = dict(await cursor.fetchone())
    assert row["is_suitable"] == 1  # BOOLEAN в SQLite хранится как 0/1
    assert row["match_reason"] == evaluation.match_reason
    assert row["cover_letter"] == evaluation.cover_letter
    assert row["resume_tips"] == evaluation.resume_tips
    assert row["processed_at"] is not None


async def test_update_evaluation_rejected_vacancy_has_no_cover_letter(db):
    await db.insert_vacancy(make_vacancy("8"))
    evaluation = VacancyEvaluation(
        is_suitable=False,
        match_reason="Требуется опыт более 6 лет",
        cover_letter="Лишний текст — модель не должна его вернуть",
        resume_tips="Добавьте примеры сложных SQL-запросов.",
    )
    assert evaluation.cover_letter is None  # модель сама обнуляет письмо
    assert await db.update_evaluation("8", evaluation) is True

    async with db._conn.execute("SELECT * FROM vacancies WHERE id = '8'") as cursor:
        row = dict(await cursor.fetchone())
    assert row["is_suitable"] == 0
    assert row["cover_letter"] is None


async def test_update_evaluation_unknown_id_returns_false(db):
    evaluation = VacancyEvaluation(is_suitable=False, match_reason="—", resume_tips="—")
    assert await db.update_evaluation("missing", evaluation) is False


async def test_get_processed_vacancies_suitable_first(db):
    await db.insert_vacancy(make_vacancy("1"))
    await db.insert_vacancy(make_vacancy("2"))
    await db.insert_vacancy(make_vacancy("3"))
    await db.update_evaluation(
        "1",
        VacancyEvaluation(is_suitable=False, match_reason="Требуется больше опыта", resume_tips="—"),
    )
    await db.update_evaluation(
        "2",
        VacancyEvaluation(is_suitable=True, match_reason="Опыт совпадает", cover_letter="Письмо", resume_tips="—"),
    )

    rows = await db.get_processed_vacancies()
    assert [row["id"] for row in rows] == ["2", "1"]  # подходящие первыми
    assert rows[0]["is_suitable"] == 1
    assert rows[0]["cover_letter"] == "Письмо"
    assert rows[1]["is_suitable"] == 0
    assert len(await db.get_unprocessed_vacancies()) == 1  # "3" осталась необработанной


async def test_operations_before_init_raise(tmp_path):
    db = Database(tmp_path / "never_created.db")
    with pytest.raises(RuntimeError):
        await db.vacancy_exists("1")
