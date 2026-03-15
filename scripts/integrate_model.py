"""
Скрипт для интеграции обученной GLiNER модели с Colab/Drive на локальное устройство.

Использование:
    # 1. Распаковать архив и сразу запустить submission:
    python scripts/integrate_model.py \\
        --model-zip  gliner_finetuned_final.zip \\
        --test-file  data/raw/private_test_dataset.csv \\
        --output     submissions/gliner_hybrid.csv

    # 2. Только распаковать (без submission):
    python scripts/integrate_model.py --model-zip gliner_finetuned_final.zip --no-predict
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import typer
from loguru import logger

app = typer.Typer(help="Интеграция обученной GLiNER модели в проект")


def _unzip_model(zip_path: Path, target_dir: Path) -> Path:
    """Распаковывает архив модели, возвращает путь к папке 'final'."""
    logger.info(f"Распаковка {zip_path} → {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        logger.info(f"Файлов в архиве: {len(members)}")
        zf.extractall(target_dir)

    # Ищем папку final внутри распакованного
    final_candidates = list(target_dir.rglob("final"))
    if final_candidates:
        final_path = final_candidates[0]
    else:
        # Если нет подпапки final — считаем корень папкой модели
        final_path = target_dir
    logger.info(f"Папка модели: {final_path}")
    return final_path


def _validate_model(model_dir: Path) -> dict:
    """Проверяет, что папка содержит все нужные файлы GLiNER."""
    required = ["gliner_config.json"]
    weights_candidates = ["model.safetensors", "pytorch_model.bin"]

    missing = [f for f in required if not (model_dir / f).exists()]
    has_weights = any((model_dir / w).exists() for w in weights_candidates)

    if missing:
        raise FileNotFoundError(f"В папке модели отсутствуют: {missing}")
    if not has_weights:
        raise FileNotFoundError(
            f"Не найдены веса модели ({weights_candidates}) в {model_dir}"
        )

    # Читаем metrics.json если есть
    metrics = {}
    metrics_path = model_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    labels_path = model_dir / "labels.json"
    labels_info = {}
    if labels_path.exists():
        labels_info = json.loads(labels_path.read_text(encoding="utf-8"))

    return {"metrics": metrics, "labels": labels_info}


def _print_model_info(model_dir: Path, info: dict) -> None:
    """Выводит информацию о модели."""
    typer.echo("\n" + "=" * 50)
    typer.echo("  GLiNER модель успешно интегрирована!")
    typer.echo("=" * 50)
    typer.echo(f"  Путь: {model_dir}")

    files = list(model_dir.iterdir())
    total_mb = sum(f.stat().st_size for f in files if f.is_file()) / 1024 / 1024
    typer.echo(f"  Файлов: {len(files)}, размер: {total_mb:.1f} MB")

    if info.get("metrics"):
        m = info["metrics"]
        typer.echo(f"  F1 на val: {m.get('f1', 'N/A'):.4f}")
        typer.echo(f"  Precision: {m.get('precision', 'N/A'):.4f}")
        typer.echo(f"  Recall:    {m.get('recall', 'N/A'):.4f}")

    if info.get("labels"):
        labels = info["labels"].get("labels", [])
        typer.echo(f"  Меток: {len(labels)}")

    typer.echo("=" * 50 + "\n")


@app.command()
def main(
    model_zip: Path = typer.Option(
        ..., "--model-zip", "-z",
        help="Путь к ZIP-архиву с обученной моделью (gliner_finetuned_final.zip)"
    ),
    output_dir: Path = typer.Option(
        Path("models/gliner_finetuned"),
        "--output-dir", "-o",
        help="Куда распаковать модель"
    ),
    test_file: Path = typer.Option(
        None, "--test-file",
        help="Тестовый датасет для генерации submission"
    ),
    submission_output: Path = typer.Option(
        Path("submissions/gliner_hybrid.csv"),
        "--output", "-s",
        help="Файл для сохранения submission"
    ),
    no_predict: bool = typer.Option(
        False, "--no-predict",
        help="Только распаковать, не запускать submission"
    ),
    mode: str = typer.Option(
        "hybrid", "--mode",
        help="Режим предсказания: hybrid | model_only | rules_only"
    ),
) -> None:
    """Интегрирует обученную GLiNER модель в проект и опционально запускает submission."""

    # --- 1. Проверяем архив ---
    if not model_zip.exists():
        logger.error(f"Архив не найден: {model_zip}")
        raise typer.Exit(1)

    # --- 2. Распаковываем ---
    final_dir = _unzip_model(model_zip, output_dir)

    # --- 3. Валидируем ---
    try:
        info = _validate_model(final_dir)
        _print_model_info(final_dir, info)
    except FileNotFoundError as e:
        logger.error(f"Невалидная модель: {e}")
        raise typer.Exit(1)

    # --- 4. Запускаем submission ---
    if no_predict:
        typer.echo("Флаг --no-predict: submission не запускаем.")
        return

    if test_file is None:
        # Пробуем найти test файл автоматически
        candidates = [
            Path("data/raw/private_test_dataset.csv"),
            Path("data/raw/test_dataset.tsv"),
            Path("data/raw/test.tsv"),
        ]
        for c in candidates:
            if c.exists():
                test_file = c
                break

    if test_file is None or not test_file.exists():
        logger.warning(
            "Тестовый файл не найден — submission не создан.\n"
            "Запусти вручную:\n"
            f"  python scripts/make_submission.py \\\n"
            f"      --input-file <test_file> \\\n"
            f"      --output-file {submission_output} \\\n"
            f"      --mode {mode} \\\n"
            f"      --model-path {final_dir} \\\n"
            f"      --model-type gliner"
        )
        return

    typer.echo(f"Запускаем submission: {test_file} → {submission_output}")
    cmd = [
        sys.executable, "scripts/make_submission.py",
        "--input-file",  str(test_file),
        "--output-file", str(submission_output),
        "--mode",        mode,
        "--model-path",  str(final_dir),
        "--model-type",  "gliner",
    ]
    logger.info(f"Команда: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)

    if result.returncode == 0:
        typer.echo(f"\nSubmission сохранён: {submission_output}")
    else:
        logger.error("Ошибка при генерации submission")
        raise typer.Exit(result.returncode)


if __name__ == "__main__":
    app()
