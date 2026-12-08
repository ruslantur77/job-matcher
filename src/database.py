"""Асинхронный слой доступа к SQLite (aiosqlite): таблица vacancies."""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from src.models import VacancyCreate, VacancyEvaluation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS vacancies (
    id           TEXT PRIMARY KEY,  -- ID вакансии на hh.ru
    url          TEXT NOT NULL,     -- веб-страница вакансии
    title        TEXT NOT NULL,     -- название вакансии
    employer     TEXT,              -- работодатель
    salary       TEXT,              -- отформатированная зарплата
    experience   TEXT,              -- требуемый опыт
    schedule     TEXT,              -- график/формат работы
    description  TEXT NOT NULL,     -- описание без HTML-тегов
    published_at TEXT NOT NULL,     -- дата публикации (ISO 8601)
    parsed_at    TEXT NOT NULL,     -- дата парсинга (ISO 8601)
    is_suitable  BOOLEAN,           -- вердикт LLM (NULL до обработки)
    match_reason TEXT,              -- причина решения LLM
    cover_letter TEXT,              -- сопроводительное письмо (если подходит)
    resume_tips  TEXT,              -- советы по доработке резюме
    processed_at TEXT               -- дата обработки LLM (ISO 8601)
);
"""


def utc_now_iso() -> str:
    """Текущее время в ISO 8601 (UTC, с явным сдвигом)."""
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Асинхронная обёртка над aiosqlite для таблицы vacancies.

    Использование:
        async with Database("data/vacancies.db") as db:
            await db.insert_vacancy(vacancy)
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        # Все записи идут через один lock: параллельные LLM-задачи
        # не перемешивают транзакции (раздел 6.2.6 ТЗ).
        self._write_lock = asyncio.Lock()

    # --- Жизненный цикл ---

    async def init_db(self) -> None:
        """Создаёт директорию БД, открывает соединение и таблицу."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(_SCHEMA)
        await self._conn.commit()

    async def close(self) -> None:
        """Закрывает соединение (идемпотентно)."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> "Database":
        await self.init_db()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("БД не инициализирована: сначала вызовите init_db()")
        return self._conn

    # --- Чтение ---

    async def vacancy_exists(self, vacancy_id: str) -> bool:
        """True, если вакансия с таким hh-ID уже сохранена (дедупликация)."""
        conn = self._require_conn()
        query = "SELECT 1 FROM vacancies WHERE id = ? LIMIT 1"
        async with conn.execute(query, (vacancy_id,)) as cursor:
            return await cursor.fetchone() is not None

    async def get_unprocessed_vacancies(self) -> list[dict[str, Any]]:
        """Все вакансии, ещё не обработанные LLM (is_suitable IS NULL)."""
        conn = self._require_conn()
        query = "SELECT * FROM vacancies WHERE is_suitable IS NULL ORDER BY parsed_at"
        async with conn.execute(query) as cursor:
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def get_processed_vacancies(self) -> list[dict[str, Any]]:
        """Все вакансии с вердиктом LLM (is_suitable IS NOT NULL), подходящие первыми."""
        conn = self._require_conn()
        query = (
            "SELECT * FROM vacancies WHERE is_suitable IS NOT NULL "
            "ORDER BY is_suitable DESC, processed_at"
        )
        async with conn.execute(query) as cursor:
            rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    # --- Запись ---

    async def insert_vacancy(self, vacancy: VacancyCreate) -> bool:
        """Сохраняет вакансию; дубликаты по id пропускаются (INSERT OR IGNORE).

        Возвращает True, если вакансия вставлена, и False, если id уже был в БД.
        """
        conn = self._require_conn()
        query = """
            INSERT OR IGNORE INTO vacancies (
                id, url, title, employer, salary, experience, schedule,
                description, published_at, parsed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        params = (
            vacancy.id,
            vacancy.url,
            vacancy.title,
            vacancy.employer,
            vacancy.salary,
            vacancy.experience,
            vacancy.schedule,
            vacancy.description,
            vacancy.published_at,
            vacancy.parsed_at,
        )
        async with self._write_lock:
            cursor = await conn.execute(query, params)
            await conn.commit()
        return cursor.rowcount > 0

    async def update_evaluation(self, vacancy_id: str, eval_data: VacancyEvaluation) -> bool:
        """Записывает вердикт LLM и processed_at по вакансии.

        Возвращает True, если строка найдена и обновлена.
        """
        conn = self._require_conn()
        query = """
            UPDATE vacancies
            SET is_suitable = ?,
                match_reason = ?,
                cover_letter = ?,
                resume_tips = ?,
                processed_at = ?
            WHERE id = ?
            """
        params = (
            eval_data.is_suitable,
            eval_data.match_reason,
            eval_data.cover_letter,
            eval_data.resume_tips,
            utc_now_iso(),
            vacancy_id,
        )
        async with self._write_lock:
            cursor = await conn.execute(query, params)
            await conn.commit()
        return cursor.rowcount > 0
