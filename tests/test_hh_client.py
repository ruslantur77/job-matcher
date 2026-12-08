"""Тесты HHClient: заголовки, параметры поиска, дедупликация, HTML, лимиты, паузы."""

import asyncio

import httpx
import pytest
import respx

from src.config import Settings
from src.database import Database
from src.hh_client import DETAIL_REQUEST_PAUSE_SECONDS, HHClient, clean_html, format_salary
from src.models import VacancyCreate

HH_API_URL = "https://api.hh.ru"  # API-хост для моков; веб-ссылки alternate_url остаются на hh.ru


def make_settings(**overrides) -> Settings:
    base = dict(
        hh_user_agent="Test-Agent/1.0 (test@example.com)",
        hh_search_text="Аналитик данных",
        hh_period_days=3,
        hh_target_new_vacancies=10,
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
async def db(tmp_path):
    database = Database(tmp_path / "vacancies.db")
    await database.init_db()
    yield database
    await database.close()


@pytest.fixture
async def make_client(db):
    """Фабрика клиентов с разными настройками; закрывает все клиенты после теста."""
    clients: list[HHClient] = []

    async def _make(settings: Settings) -> HHClient:
        hh_client = HHClient(settings, db)
        clients.append(hh_client)
        return hh_client

    yield _make
    for hh_client in clients:
        await hh_client.aclose()


def search_payload(items: list[dict], page: int = 0, pages: int = 1) -> dict:
    return {"items": items, "found": len(items), "pages": pages, "page": page, "per_page": 50}


def search_item(vacancy_id: str) -> dict:
    return {
        "id": vacancy_id,
        "name": f"Вакансия {vacancy_id}",
        "alternate_url": f"https://hh.ru/vacancy/{vacancy_id}",
    }


def detail_response(
    vacancy_id: str,
    description_html: str = "<p>Описание вакансии</p>",
    salary: dict | None = None,
) -> dict:
    return {
        "id": vacancy_id,
        "name": f"Вакансия {vacancy_id}",
        "alternate_url": f"https://hh.ru/vacancy/{vacancy_id}",
        "employer": {"name": "ООО Тест"},
        "salary": salary,
        "experience": {"id": "between1And3", "name": "От 1 года до 3 лет"},
        "schedule": {"id": "remote", "name": "Удалённая работа"},
        "description": description_html,
        "published_at": "2026-12-04T10:00:00+0300",
    }


async def seed_vacancy(db: Database, vacancy_id: str) -> None:
    """Вставляет вакансию напрямую в БД — как будто она уже была спарсена раньше."""
    await db.insert_vacancy(
        VacancyCreate(
            id=vacancy_id,
            url=f"https://hh.ru/vacancy/{vacancy_id}",
            title="Существующая вакансия",
            description="Уже лежит в базе",
            published_at="2026-12-01T10:00:00+0300",
            parsed_at="2026-12-05T09:00:00+00:00",
        )
    )


# --- Юнит-тесты helpers ---


def test_clean_html():
    assert clean_html("<p>Привет</p> <p>Мир</p>") == "Привет\nМир"
    assert clean_html("") == ""
    cleaned = clean_html("<ul><li>SQL</li><li>Excel</li></ul>")
    assert "<li>" not in cleaned and "SQL" in cleaned and "Excel" in cleaned


def test_format_salary():
    assert format_salary(None) == "Не указана"
    assert format_salary({}) == "Не указана"
    assert format_salary({"from": None, "to": None, "currency": "RUR"}) == "Не указана"
    assert (
        format_salary({"from": 100000, "to": 150000, "currency": "RUR", "gross": True})
        == "от 100 000 до 150 000 ₽ (до вычета НДФЛ)"
    )
    assert format_salary({"from": 3000, "currency": "USD"}) == "от 3 000 $"
    assert format_salary({"to": 5000, "currency": "EUR", "gross": False}) == "до 5 000 € (на руки)"
    assert format_salary({"from": 1, "to": 2, "currency": "XYZ"}) == "от 1 до 2 XYZ"


# --- Интеграционные тесты клиента с respx ---


@respx.mock
async def test_search_headers_and_default_params(make_client):
    client = await make_client(make_settings())
    route = respx.get(f"{HH_API_URL}/vacancies").respond(200, json=search_payload(items=[], pages=1))

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 0
    assert route.called
    request = route.calls.last.request
    assert request.headers["User-Agent"] == "Test-Agent/1.0 (test@example.com)"
    assert "Authorization" not in request.headers  # токен не задан
    params = request.url.params
    assert params["text"] == "Аналитик данных"
    assert params["period"] == "3"
    assert params["order_by"] == "publication_time"
    assert params["per_page"] == "50"
    assert params["page"] == "0"
    assert "area" not in params
    assert "schedule" not in params
    assert "experience" not in params


@respx.mock
async def test_authorization_header_when_token_set(make_client):
    client = await make_client(make_settings(hh_api_token="secret-token"))
    route = respx.get(f"{HH_API_URL}/vacancies").respond(200, json=search_payload(items=[], pages=1))

    await client.collect_new_vacancies()

    assert route.calls.last.request.headers["Authorization"] == "Bearer secret-token"


@respx.mock
async def test_search_params_include_filters(make_client):
    client = await make_client(
        make_settings(hh_area="1", hh_schedule="remote", hh_experience="between1And3")
    )
    route = respx.get(f"{HH_API_URL}/vacancies").respond(200, json=search_payload(items=[], pages=1))

    await client.collect_new_vacancies()

    params = route.calls.last.request.url.params
    assert params["area"] == "1"
    assert params["schedule"] == "remote"
    assert params["experience"] == "between1And3"


@respx.mock
async def test_duplicates_skipped_without_detail_requests(make_client, db):
    await seed_vacancy(db, "111")
    client = await make_client(make_settings())
    respx.get(f"{HH_API_URL}/vacancies").respond(
        200, json=search_payload([search_item("111"), search_item("222")], pages=1)
    )
    detail_222 = respx.get(f"{HH_API_URL}/vacancies/222").respond(200, json=detail_response("222"))
    detail_111 = respx.get(f"{HH_API_URL}/vacancies/111").respond(200, json=detail_response("111"))

    stats = await client.collect_new_vacancies()

    assert stats.duplicates_skipped == 1
    assert stats.new_saved == 1
    assert detail_222.called
    assert not detail_111.called  # дубликат не тянет детали из API
    assert await db.vacancy_exists("222")


@respx.mock
async def test_html_cleaned_and_fields_saved(make_client, db):
    client = await make_client(make_settings())
    respx.get(f"{HH_API_URL}/vacancies").respond(200, json=search_payload([search_item("333")], pages=1))
    salary = {"from": 150000, "to": 200000, "currency": "RUR", "gross": False}
    respx.get(f"{HH_API_URL}/vacancies/333").respond(
        200,
        json=detail_response(
            "333",
            description_html="<p>Знание <b>SQL</b> и Excel.</p><ul><li>Python</li></ul>",
            salary=salary,
        ),
    )

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 1
    rows = await db.get_unprocessed_vacancies()
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == "333"
    assert row["url"] == "https://hh.ru/vacancy/333"
    assert row["title"] == "Вакансия 333"
    assert row["employer"] == "ООО Тест"
    assert row["salary"] == "от 150 000 до 200 000 ₽ (на руки)"
    assert row["experience"] == "От 1 года до 3 лет"
    assert row["schedule"] == "Удалённая работа"
    assert row["published_at"] == "2026-12-04T10:00:00+0300"
    assert row["parsed_at"] is not None
    assert row["is_suitable"] is None  # до LLM-обработки вердикта нет
    description = row["description"]
    assert "SQL" in description and "Excel" in description and "Python" in description
    assert "<p>" not in description and "<b>" not in description and "<li>" not in description


@respx.mock
async def test_fallback_web_url_when_alternate_url_missing(make_client, db):
    """Без alternate_url ссылка в БД — веб-ссылка hh.ru, а не API-хост api.hh.ru."""
    client = await make_client(make_settings())
    respx.get(f"{HH_API_URL}/vacancies").respond(
        200, json=search_payload([search_item("999")], pages=1)
    )
    details = detail_response("999")
    del details["alternate_url"]
    respx.get(f"{HH_API_URL}/vacancies/999").respond(200, json=details)

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 1
    row = (await db.get_unprocessed_vacancies())[0]
    assert row["url"] == "https://hh.ru/vacancy/999"


@respx.mock
async def test_collect_stops_on_target(make_client, db):
    client = await make_client(make_settings(hh_target_new_vacancies=2))
    respx.get(f"{HH_API_URL}/vacancies").respond(
        200,
        json=search_payload([search_item("1"), search_item("2"), search_item("3")], pages=1),
    )
    for vacancy_id in ("1", "2", "3"):
        respx.get(f"{HH_API_URL}/vacancies/{vacancy_id}").respond(
            200, json=detail_response(vacancy_id)
        )

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 2
    assert stats.target_reached is True
    assert not await db.vacancy_exists("3")  # третья вакансия не запрашивалась


@respx.mock
async def test_collect_stops_when_pages_exhausted(make_client, db):
    client = await make_client(make_settings(hh_target_new_vacancies=10))
    page_payloads = {
        0: search_payload([search_item("10")], page=0, pages=2),
        1: search_payload([search_item("11")], page=1, pages=2),
    }

    def paginate(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=page_payloads[int(request.url.params["page"])])

    search_route = respx.get(f"{HH_API_URL}/vacancies").mock(side_effect=paginate)
    respx.get(f"{HH_API_URL}/vacancies/10").respond(200, json=detail_response("10"))
    respx.get(f"{HH_API_URL}/vacancies/11").respond(200, json=detail_response("11"))

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 2
    assert stats.pages_scanned == 2
    assert stats.target_reached is False
    assert len(search_route.calls) == 2  # страница 2 не запрашивалась: page >= pages - 1


@respx.mock
async def test_pause_between_detail_requests(make_client, monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = await make_client(make_settings())
    respx.get(f"{HH_API_URL}/vacancies").respond(
        200,
        json=search_payload([search_item("1"), search_item("2"), search_item("3")], pages=1),
    )
    for vacancy_id in ("1", "2", "3"):
        respx.get(f"{HH_API_URL}/vacancies/{vacancy_id}").respond(
            200, json=detail_response(vacancy_id)
        )

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 3
    # Пауза только МЕЖДУ тремя детальными запросами: 0.25 дважды
    assert sleeps == [DETAIL_REQUEST_PAUSE_SECONDS, DETAIL_REQUEST_PAUSE_SECONDS]


@respx.mock
async def test_detail_error_is_skipped(make_client, db):
    client = await make_client(make_settings())
    respx.get(f"{HH_API_URL}/vacancies").respond(
        200, json=search_payload([search_item("777"), search_item("888")], pages=1)
    )
    respx.get(f"{HH_API_URL}/vacancies/777").respond(500, json={"error": "boom"})
    respx.get(f"{HH_API_URL}/vacancies/888").respond(200, json=detail_response("888"))

    stats = await client.collect_new_vacancies()

    assert stats.fetch_errors == 1
    assert stats.new_saved == 1
    assert not await db.vacancy_exists("777")
    assert await db.vacancy_exists("888")


@respx.mock
async def test_empty_search_result(make_client):
    client = await make_client(make_settings())
    route = respx.get(f"{HH_API_URL}/vacancies").respond(200, json=search_payload(items=[], pages=0))

    stats = await client.collect_new_vacancies()

    assert stats.new_saved == 0
    assert stats.pages_scanned == 1
    assert stats.target_reached is False
    assert len(route.calls) == 1  # пагинация сразу остановлена
