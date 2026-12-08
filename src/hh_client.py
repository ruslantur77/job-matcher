"""Сбор вакансий hh.ru: выдача и карточки из SSR-состояния HH-Lux-InitialState.

Публичный API api.hh.ru с апреля 2026 закрыт для запросов без токена
работодателя, поэтому данные берутся из JSON, встроенного в HTML страниц сайта.
"""

import asyncio
import html as html_lib
import json
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from bs4 import BeautifulSoup
from curl_cffi.requests import AsyncSession, RequestsError
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.database import Database, utc_now_iso
from src.models import VacancyCreate

# Пауза между запросами карточек /vacancy/{id} (rate-limit hh.ru, раздел 6.1.4 ТЗ)
DETAIL_REQUEST_PAUSE_SECONDS = 0.25
# Пауза между страницами выдачи: страница весит ~1.5 МБ
PAGE_PAUSE_SECONDS = 1.0

# Признаки языка запросов hh.ru: операторы, кавычки, скобки, ! и *
_QUERY_SYNTAX = re.compile(r'\b(AND|OR|NOT)\b|[()"!*]')

_INITIAL_STATE = re.compile(
    r'<template[^>]*id="HH-Lux-InitialState"[^>]*>(.*?)</template>', re.S
)

# Сайт отдаёт experience/schedule кодами, а не названиями, как API
_EXPERIENCE_NAMES = {
    "noExperience": "Нет опыта",
    "between1And3": "От 1 года до 3 лет",
    "between3And6": "От 3 до 6 лет",
    "moreThan6": "Более 6 лет",
}
_SCHEDULE_NAMES = {
    "fullDay": "Полный день",
    "shift": "Сменный график",
    "flexible": "Гибкий график",
    "remote": "Удалённая работа",
    "flyInFlyOut": "Вахтовый метод",
}

# Популярные валюты -> символы; остальные коды выводятся как есть
_CURRENCY_SYMBOLS = {
    "RUR": "₽",
    "RUB": "₽",
    "USD": "$",
    "EUR": "€",
    "KZT": "₸",
    "UAH": "₴",
    "BYN": "Br",
}


def clean_html(html: str) -> str:
    """Убирает HTML-теги из описания вакансии (раздел 6.1.5 ТЗ)."""
    return BeautifulSoup(html, "html.parser").get_text(separator="\n", strip=True)


def _format_number(value: int | float) -> str:
    """150000 -> '150 000'."""
    return f"{value:,.0f}".replace(",", " ")


def format_salary(salary: dict[str, Any] | None) -> str:
    """Форматирует объект зарплаты в строку для БД (раздел 5 ТЗ)."""
    if not salary:
        return "Не указана"
    salary_from = salary.get("from")
    salary_to = salary.get("to")
    if salary_from is not None and salary_to is not None:
        amount = f"от {_format_number(salary_from)} до {_format_number(salary_to)}"
    elif salary_from is not None:
        amount = f"от {_format_number(salary_from)}"
    elif salary_to is not None:
        amount = f"до {_format_number(salary_to)}"
    else:
        return "Не указана"

    currency_code = salary.get("currency") or ""
    if currency_code:
        amount += f" {_CURRENCY_SYMBOLS.get(currency_code, currency_code)}"
    gross = salary.get("gross")
    if gross is True:
        amount += " (до вычета НДФЛ)"
    elif gross is False:
        amount += " (на руки)"
    return amount


class CollectStats(BaseModel):
    """Итоги этапа парсинга — для CLI-сводки в main.py (этап 4)."""

    pages_scanned: int = 0
    items_seen: int = 0
    duplicates_skipped: int = 0
    fetch_errors: int = 0
    new_saved: int = 0
    target_reached: bool = False


class HHClient:
    """Клиент hh.ru поверх curl_cffi.AsyncSession + сборщик новых вакансий."""

    base_url = "https://hh.ru"

    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self._client = AsyncSession(
            headers={
                "User-Agent": settings.hh_user_agent,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "ru-RU,ru;q=0.9",
            },
            timeout=30.0,
            impersonate="chrome",
        )

    async def __aenter__(self) -> "HHClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Закрывает HTTP-сессию."""
        await self._client.close()

    # --- Низкоуровневые запросы ---

    async def _get_state(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET страницы hh.ru -> JSON из <template id="HH-Lux-InitialState">."""
        for attempt in range(3):
            response = await self._client.get(f"{self.base_url}{path}", params=params)
            if response.status_code in (403, 429, 503):
                await asyncio.sleep(2**attempt)  # 1, 2, 4 с — троттлинг/антибот
                continue
            response.raise_for_status()
            match = _INITIAL_STATE.search(response.text)
            if match is None:
                raise ValueError(f"нет HH-Lux-InitialState на {path} (капча?)")
            return json.loads(html_lib.unescape(match.group(1)))
        response.raise_for_status()  # последний 403/429 -> HTTPError
        raise RuntimeError("unreachable")

    def _search_params(self, page: int) -> dict[str, str | int | list[str]]:
        """Параметры /search/vacancy; period сайт игнорирует — отсечём по дате."""
        text = self.settings.hh_search_text
        params: dict[str, str | int | list[str]] = {
            "text": text,
            "search_field": "name",  # только название, не описание/компания
            "order_by": "publication_time",
            "items_on_page": 100,
            "page": page,
        }
        if not _QUERY_SYNTAX.search(text):
            params["no_magic"] = "true"
        for field, param in (
            ("hh_area", "area"),
            ("hh_schedule", "schedule"),
            ("hh_experience", "experience"),
        ):
            value = getattr(self.settings, field)
            if value:
                # список через запятую -> повторяющийся параметр (OR внутри фильтра)
                values = [v.strip() for v in str(value).split(",") if v.strip()]
                params[param] = values[0] if len(values) == 1 else values
        return params

    async def _search_page(self, page: int) -> dict[str, Any]:
        """Страница поисковой выдачи: vacancySearchResult из SSR-состояния."""
        state = await self._get_state("/search/vacancy", self._search_params(page))
        return state["vacancySearchResult"]

    async def _fetch_description(self, vacancy_id: str) -> str:
        """Карточка /vacancy/{id}: полный HTML-текст описания."""
        state = await self._get_state(f"/vacancy/{vacancy_id}")
        vacancy = state["vacancyView"]["vacancyFull"]["vacancy"]
        return vacancy.get("description") or ""

    # --- Преобразование выдачи в модель БД ---

    def _to_vacancy_create(self, item: dict[str, Any], description_html: str) -> VacancyCreate:
        vacancy_id = str(item["vacancyId"])
        comp = item.get("compensation") or {}
        salary = {  # приводим к виду, который понимает format_salary
            "from": comp.get("from"),
            "to": comp.get("to"),
            "currency": comp.get("currencyCode"),
            "gross": comp.get("gross"),
        }
        company = item.get("company") or {}
        experience = item.get("workExperience")
        schedule = item.get("@workSchedule")
        return VacancyCreate(
            id=vacancy_id,
            url=(item.get("links") or {}).get("desktop")
            or f"{self.base_url}/vacancy/{vacancy_id}",
            title=item["name"],
            employer=company.get("visibleName") or company.get("name"),
            salary=format_salary(salary),
            experience=_EXPERIENCE_NAMES.get(experience, experience),
            schedule=_SCHEDULE_NAMES.get(schedule, schedule),
            description=clean_html(description_html),
            published_at=item["publicationTime"]["$"],
            parsed_at=utc_now_iso(),
        )

    # --- Основной сбор (раздел 6.1 ТЗ) ---

    async def collect_new_vacancies(self) -> CollectStats:
        """Пагинирует выдачу, пропускает дубликаты и сохраняет новые вакансии."""
        stats = CollectStats()
        target = self.settings.hh_target_new_vacancies
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.settings.hh_period_days)
        seen: set[str] = set()  # страницы выдачи пересекаются — дедуп и внутри запуска
        page = 0
        needs_pause = False
        while True:
            result = await self._search_page(page)
            stats.pages_scanned += 1
            items = result.get("vacancies") or []
            stats.items_seen += len(items)
            fresh_on_page = 0
            for item in items:
                if stats.new_saved >= target:
                    break
                vacancy_id = str(item.get("vacancyId") or "")
                published_raw = (item.get("publicationTime") or {}).get("$")
                if not vacancy_id or not published_raw:
                    stats.fetch_errors += 1
                    continue
                try:
                    published = datetime.fromisoformat(published_raw)
                except ValueError:
                    stats.fetch_errors += 1
                    continue
                if published < cutoff:
                    continue  # выдача по убыванию даты: дальше только старше
                fresh_on_page += 1
                if vacancy_id in seen:
                    stats.duplicates_skipped += 1
                    continue
                seen.add(vacancy_id)
                if await self.db.vacancy_exists(vacancy_id):
                    stats.duplicates_skipped += 1
                    continue
                if needs_pause:
                    await asyncio.sleep(DETAIL_REQUEST_PAUSE_SECONDS)
                needs_pause = True
                try:
                    description = await self._fetch_description(vacancy_id)
                    vacancy = self._to_vacancy_create(item, description)
                except (RequestsError, KeyError, ValueError, ValidationError):
                    stats.fetch_errors += 1
                    continue
                if await self.db.insert_vacancy(vacancy):
                    stats.new_saved += 1
                else:
                    stats.duplicates_skipped += 1
            last_page = ((result.get("paging") or {}).get("lastPage") or {}).get("page", 0)
            if stats.new_saved >= target or not items or fresh_on_page == 0 or page >= last_page:
                stats.target_reached = stats.new_saved >= target
                return stats
            page += 1
            await asyncio.sleep(PAGE_PAUSE_SECONDS)