"""Тесты CLI-пайплайна: ранние выходы по конфигу и генерация markdown-отчёта."""

from src.config import Settings
from src.main import main, write_report


def make_settings(tmp_path, **overrides) -> Settings:
    resume = tmp_path / "resume.md"
    resume.write_text("# Резюме теста\n\nSQL, Python.", encoding="utf-8")
    base = dict(
        resume_path=resume,
        db_path=tmp_path / "data" / "vacancies.db",
        llm_api_key="test-key",
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


async def test_main_returns_1_without_resume(tmp_path):
    settings = make_settings(tmp_path, resume_path=tmp_path / "missing.md")
    assert await main(settings=settings) == 1


async def test_main_returns_1_without_llm_key(tmp_path):
    settings = make_settings(tmp_path, llm_api_key=None)
    assert await main(settings=settings) == 1


def test_write_report_contains_suitable_and_rejected(tmp_path):
    vacancies = [
        {
            "id": "1",
            "title": "Аналитик данных",
            "employer": "ООО Ромашка",
            "salary": "от 150 000 ₽",
            "experience": "От 1 года до 3 лет",
            "url": "https://hh.ru/vacancy/1",
            "is_suitable": True,
            "match_reason": "Опыт с SQL и Python совпадает",
            "cover_letter": "Здравствуйте!\nГотов обсудить детали.",
            "resume_tips": "Пункт 1\nПункт 2",
        },
        {
            "id": "2",
            "title": "ML-инженер",
            "employer": "ООО Лютик",
            "salary": "Не указана",
            "experience": "От 3 до 6 лет",
            "url": "https://hh.ru/vacancy/2",
            "is_suitable": False,
            "match_reason": "Требуется ML-опыт, которого нет в резюме",
            "cover_letter": None,
            "resume_tips": "Пройти курс ML",
        },
        {
            "id": "3",
            "title": "Вакансия без советов",
            "employer": None,
            "salary": "Не указана",
            "experience": None,
            "url": "https://hh.ru/vacancy/3",
            "is_suitable": False,
            "match_reason": "Смена профессии",
            "cover_letter": None,
            "resume_tips": None,
        },
    ]

    path = write_report(vacancies, tmp_path / "data" / "report.md")
    text = path.read_text(encoding="utf-8")

    assert path.parent.exists()  # директория data создана автоматически
    assert "Подходящих вакансий: **1**" in text
    assert "Отклонённых вакансий: **2**" in text
    assert "### Аналитик данных" in text
    assert "- Компания: ООО Ромашка" in text
    assert "- Ссылка: https://hh.ru/vacancy/1" in text
    assert "> Здравствуйте!" in text  # письмо — multiline blockquote
    assert "> Готов обсудить детали." in text
    assert "- Пункт 1" in text and "- Пункт 2" in text
    assert "- **ML-инженер** (ООО Лютик) — Требуется ML-опыт, которого нет в резюме" in text
    assert "  - Советы: Пройти курс ML" in text
    assert "- **Вакансия без советов** (—) — Смена профессии" in text
    assert text.count("  - Советы:") == 1  # у вакансии без советов блока нет


def test_write_report_empty(tmp_path):
    path = write_report([], tmp_path / "report.md")
    text = path.read_text(encoding="utf-8")
    assert "Подходящих вакансий: **0**" in text
    assert "Нет подходящих вакансий" in text
