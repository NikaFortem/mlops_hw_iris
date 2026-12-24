"""Builds loadtest/REPORT.md from the CSV files written by loadtest/run.sh.

    python loadtest/make_report.py

Uses only the standard library.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = ROOT / "REPORT.md"

_UNITS = {"b": 1, "kib": 1024, "mib": 1024**2, "gib": 1024**3, "kb": 1000, "mb": 1000**2, "gb": 1000**3}


def _mem_bytes(text: str) -> float:
    m = re.match(r"\s*([\d.]+)\s*([a-zA-Z]+)", text)
    if not m:
        return 0.0
    return float(m.group(1)) * _UNITS.get(m.group(2).lower(), 1)


def docker_stats(path: Path) -> tuple[str, str, str]:
    cpus, mems = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                cpu, mem = line.split(",", 1)
                cpus.append(float(cpu.strip().rstrip("%")))
                mems.append(_mem_bytes(mem.split("/")[0]))
            except ValueError:
                continue
    # docker stats takes ~1-2 s per sample; the first sample is often idle.
    busy = [c for c in cpus if c > 1] or cpus
    if not busy:
        return "—", "—", "—"
    return (f"{sum(busy) / len(busy):.0f}%", f"{max(busy):.0f}%", f"{max(mems) / 1024**2:.0f} MiB")


def read_stats(path: Path) -> dict[str, dict[str, str]]:
    with path.open() as f:
        return {row["Name"]: row for row in csv.DictReader(f)}


def fmt_ms(v: str) -> str:
    try:
        return f"{float(v):.0f}"
    except (TypeError, ValueError):
        return "—"


def section(run_dir: Path) -> list[str]:
    env = dict(
        line.split("=", 1) for line in (run_dir / "env.txt").read_text().splitlines() if "=" in line
    ) if (run_dir / "env.txt").exists() else {}
    lines = [f"### uvicorn workers: {env.get('workers', run_dir.name)}", ""]
    if env:
        mem_gb = int(env.get("docker_vm_memory_bytes", "0") or 0) / 1024**3
        lines += [
            f"- Образ: `{env.get('image')}`",
            f"- Digest: `{env.get('image_digest')}`",
            f"- Лимиты контейнера: `{env.get('container_limits')}`, длительность сценария {env.get('duration')}",
            f"- Хост: {env.get('host')}, {env.get('host_cpus')} CPU; VM Docker: {env.get('docker_vm_cpus')} CPU, {mem_gb:.1f} GiB",
            f"- Генератор нагрузки: locust на том же хосте, {env.get('locust_processes')} процесса",
            f"- Дата: {env.get('date')}",
            "",
        ]
    lines += [
        "| Пользователи | Запросов | RPS всего | RPS успешных | p50, мс | p95, мс | p99, мс | max, мс | Ошибки | CPU сред. / макс. | RAM макс. |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    files = sorted(run_dir.glob("u*_stats.csv"), key=lambda p: int(re.findall(r"u(\d+)_", p.name)[0]))
    for stats_file in files:
        users = re.findall(r"u(\d+)_", stats_file.name)[0]
        rows = read_stats(stats_file)
        agg = rows.get("Aggregated") or next(iter(rows.values()))
        total = int(agg["Request Count"])
        failed = int(agg["Failure Count"])
        err = f"{failed} ({100 * failed / total:.2f}%)" if total else "—"
        cpu_avg, cpu_max, mem = docker_stats(run_dir / f"u{users}_docker.csv")
        rps = float(agg["Requests/s"])
        ok_rps = rps * (total - failed) / total if total else 0.0
        lines.append(
            f"| {users} | {total} | {rps:.0f} | {ok_rps:.0f} | {fmt_ms(agg['50%'])} | "
            f"{fmt_ms(agg['95%'])} | {fmt_ms(agg['99%'])} | {fmt_ms(agg['Max Response Time'])} | "
            f"{err} | {cpu_avg} / {cpu_max} | {mem} |"
        )
    failures = sorted(run_dir.glob("u*_failures.csv"), key=lambda p: int(re.findall(r"u(\d+)_", p.name)[0]))
    fail_rows = []
    for f in failures:
        with f.open() as fh:
            for row in csv.DictReader(fh):
                fail_rows.append(f"| {f.name.split('_')[0][1:]} | {row['Name']} | {row['Error']} | {row['Occurrences']} |")
    if fail_rows:
        lines += ["", "Ошибки по типам:", "", "| Пользователи | Запрос | Ошибка | Сколько |", "|---:|---|---|---:|", *fail_rows]
    lines.append("")
    return lines


def main() -> None:
    runs = sorted(p for p in RESULTS.glob("workers-*") if p.is_dir())
    if not runs:
        raise SystemExit("no results: run loadtest/run.sh first")
    out = [
        "# Отчёт о нагрузочном тестировании",
        "",
        "Сервис: классификатор ирисов по Open Inference Protocol v2 (`POST /v2/models/iris/infer`).",
        "Профиль нагрузки (`loadtest/locustfile.py`): каждый виртуальный пользователь с паузой 0–10 мс шлёт запросы",
        "инференса со случайными корректными признаками (95 %) и иногда читает метаданные модели (5 %).",
        "Ответ инференса проверяется: статус 200 и три вероятности на выходе. Любой другой ответ считается ошибкой.",
        "Сценарии: 10, 50, 100 и 200 одновременных пользователей, по 60 секунд каждый.",
        "Перцентили задержки считаются по всем ответам, включая быстрые отказы 503.",
        "В образе uvicorn запущен с `--limit-concurrency 64`: соединения сверх 64 на процесс",
        "сразу получают 503, а не ждут в очереди. Поэтому кроме общего RPS приведён RPS успешных ответов.",
        "",
        "Как повторить:",
        "",
        "```bash",
        "pip install locust",
        "loadtest/run.sh ghcr.io/nikafortem/iris-oip:1.0.0 1   # конфигурация образа по умолчанию",
        "loadtest/run.sh ghcr.io/nikafortem/iris-oip:1.0.0 4   # 4 процесса uvicorn для сравнения",
        "python loadtest/make_report.py",
        "```",
        "",
        "## Результаты",
        "",
    ]
    for run in runs:
        out += section(run)
    # Keep the hand-written conclusions when the tables are rebuilt.
    conclusions = "## Выводы\n\n_Заполняется по результатам._\n"
    if REPORT.exists():
        old = REPORT.read_text(encoding="utf-8")
        if "## Выводы" in old:
            conclusions = old[old.index("## Выводы"):]
    REPORT.write_text("\n".join(out) + conclusions, encoding="utf-8")
    print(f"written {REPORT}")


if __name__ == "__main__":
    main()
