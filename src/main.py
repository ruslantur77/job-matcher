"""CLI-точка входа пайплайна: парсинг hh.ru -> LLM-скоринг -> сводка и markdown-отчёт."""

import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from src.config import Settings, get_settings
from src.database import Database
from src.hh_client import CollectStats, HHClient
from src.llm_service import LLMService, ProcessStats

console = Console()


def _dash(value: str | None) -> str:
    """None/пустая строка -> прочерк для отчёта."""
    return value or "—"


def _blockquote(text: str) -> str:
    """Каждая строка текста с префиксом '> ' (multiline blockquote для Markdown)."""
    return "\n".join(f"> {line}" for line in text.splitlines())


def write_report(vacancies: list[dict[str, Any]], report_path: Path) -> Path:
    """Markdown-отчёт: подходящие вакансии с письмами, отклонённые — с причинами."""
    suitable = [v for v in vacancies if v["is_suitable"]]
    rejected = [v for v in vacancies if not v["is_suitable"]]
    lines = [
        "# Отчёт по вакансиям hh.ru",
        "",
        f"_Дата генерации: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC_",
        "",
        f"- Подходящих вакансий: **{len(suitable)}**",
        f"- Отклонённых вакансий: **{len(rejected)}**",
        "",
        "## Подходящие вакансии",
        "",
    ]
    if suitable:
        for v in suitable:
            lines += [
                f"### {_dash(v['title'])}",
                "",
                f"- Компания: {_dash(v.get('employer'))}",
                f"- Зарплата: {_dash(v.get('salary'))}",
                f"- Опыт: {_dash(v.get('experience'))}",
                f"- Ссылка: {v['url']}",
                "",
                f"**Почему подходит:** {v['match_reason']}",
                "",
                "**Советы по резюме:**",
                *(
                    f"- {tip}"
                    for tip in (v.get("resume_tips") or "").splitlines()
                    if tip.strip()
                ),
                "",
                "**Сопроводительное письмо:**",
                "",
                _blockquote(v["cover_letter"] or ""),
                "",
            ]
    else:
        lines += [
            "_Нет подходящих вакансий — обратите внимание на советы из отклонённых._",
            "",
        ]
    if rejected:
        lines += ["## Отклонённые вакансии", ""]
        for v in rejected:
            lines.append(f"- **{_dash(v['title'])}** ({_dash(v.get('employer'))}) — {v['match_reason']}")
            tips = [t.strip() for t in (v.get("resume_tips") or "").splitlines() if t.strip()]
            if tips:
                lines.append(f"  - Советы: {'; '.join(tips)}")
        lines.append("")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


async def _collect_with_status(settings: Settings, db: Database) -> CollectStats:
    """Парсинг hh.ru со статус-спиннером rich.status (раздел 6.3.2 ТЗ)."""
    async with HHClient(settings, db) as client:
        with console.status("[bold green]Парсинг вакансий hh.ru..."):
            return await client.collect_new_vacancies()


async def _evaluate_with_progress(
    settings: Settings,
    db: Database,
    rows: list[dict[str, Any]],
) -> ProcessStats:
    """LLM-скоринг с прогресс-баром «Обработано X из Y» (раздел 6.3.3 ТЗ)."""
    if not rows:
        console.print("Вакансий для оценки нет: все уже обработаны.")
        return ProcessStats()
    service = LLMService(settings, db)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task(f"Обработано 0 из {len(rows)}", total=len(rows))

        async def on_progress(done: int, total: int) -> None:
            progress.update(
                task_id,
                completed=done,
                description=f"Обработано [cyan]{done}[/cyan] из [cyan]{total}[/cyan]",
            )

        return await service.process_pending(on_progress=on_progress)


def _print_summary(collect: CollectStats, process: ProcessStats) -> None:
    """Итоговая таблица пайплайна (раздел 6.3.4 ТЗ)."""
    unsuitable = process.processed - process.suitable
    table = Table(title="Итоги пайплайна")
    table.add_column("Показатель")
    table.add_column("Значение", justify="right")
    table.add_row("Спарсено страниц выдачи", str(collect.pages_scanned))
    table.add_row("Новых вакансий спарсено", f"[green]{collect.new_saved}[/green]")
    table.add_row("Дубликатов пропущено", str(collect.duplicates_skipped))
    table.add_row("Ошибок при парсинге", str(collect.fetch_errors))
    table.add_row("Отправлено в LLM", str(process.total))
    table.add_row("Подошло (is_suitable=True)", f"[green]{process.suitable}[/green]")
    table.add_row("Не подошло (is_suitable=False)", f"[red]{unsuitable}[/red]")
    table.add_row("Ошибок при оценке (осталось NULL)", f"[yellow]{process.errors}[/yellow]")
    console.print(table)
    if not collect.target_reached:
        console.print("[dim]Цель по новым вакансиям не достигнута: выдача поиска закончилась.[/dim]")


async def main(settings: Settings | None = None) -> int:
    """Пайплайн целиком; возвращает код выхода (0 — успех, 1 — есть проблемы)."""
    settings = settings or get_settings()

    console.rule("[bold cyan]job-matcher[/bold cyan]")

    # --- Проверка конфигурации до всякой сети (раздел 6.3.1 ТЗ) ---
    if not settings.resume_path.is_file():
        console.print(f"[bold red]Резюме не найдено:[/] {settings.resume_path.resolve()}")
        console.print("Создайте файл резюме или укажите путь в переменной [bold]RESUME_PATH[/bold].")
        return 1
    if not settings.llm_api_key:
        console.print("[bold red]Не задан LLM_API_KEY[/bold red] — добавьте ключ провайдера в .env")
        return 1

    console.print(
        f"Поиск: [bold]«{settings.hh_search_text}»[/bold], период {settings.hh_period_days} дн., "
        f"цель {settings.hh_target_new_vacancies} новых вакансий"
    )
    console.print(
        f"LLM: [bold]{settings.llm_model}[/bold] @ {settings.llm_base_url}, "
        f"параллельных запросов: {settings.llm_concurrency}"
    )

    async with Database(settings.db_path) as db:
        # --- Этап 1: парсинг hh.ru ---
        collect = await _collect_with_status(settings, db)
        # --- Этап 2: LLM-скоринг необработанных вакансий ---
        rows = await db.get_unprocessed_vacancies()
        process = await _evaluate_with_progress(settings, db, rows)
        # --- Данные для отчёта (включая результаты прошлых запусков) ---
        processed = await db.get_processed_vacancies()

    report_path = write_report(processed, settings.db_path.parent / "report.md")
    _print_summary(collect, process)
    if collect.fetch_errors:
        console.print(
            f"[yellow]{collect.fetch_errors} вакансий пропущено из-за ошибок при парсинге.[/yellow]"
        )
    console.print(f"Markdown-отчёт: [bold]{report_path.resolve()}[/bold]")

    if process.errors:
        console.print(
            f"[yellow]{process.errors} вакансий не оценено (is_suitable=NULL) — "
            "перезапустите скрипт, они будут отправлены в LLM повторно.[/yellow]"
        )
        return 1
    return 0


def run() -> int:
    """Точка входа [project.scripts] hh-matcher и прямого запуска python src/main.py."""
    try:
        return asyncio.run(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]Прервано пользователем (Ctrl+C).[/yellow]")
        return 130


if __name__ == "__main__":
    sys.exit(run())
