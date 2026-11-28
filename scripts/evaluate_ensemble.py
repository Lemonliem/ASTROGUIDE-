"""
Офлайн-оценка ансамбля на тестовом сплите.

Считает:
  * MAE каждой модели по отдельности (в реальных mag/arcsec^2);
  * MAE ансамбля (среднее предсказание) - это и есть "итоговая метрика",
    которая показывается на сайте;
  * std ансамбля и MAE по горизонтам прогноза (hour_sin -> фактически час ночи).

Запуск:
    python scripts/evaluate_ensemble.py
    python scripts/evaluate_ensemble.py --model-dir mod --out ensemble_metrics.json
    python scripts/evaluate_ensemble.py --data F:\\SQM\\learn\\v7\\sqm_nowcasting_dataset.pt

Результат пишется в ensemble_metrics.json (путь можно переопределить --out).
Инференс читает этот файл через CONFIG['metrics_json'] и показывает MAE на сайте.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

# чтобы запускалось и как `python scripts/evaluate_ensemble.py`, и как `python -m scripts...`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inference.config import CONFIG  # noqa: E402
from inference.ensemble import discover_model_paths, parse_mae_from_filename  # noqa: E402
from inference.model import build_groups_index, load_model, predict_sqm  # noqa: E402

BATCH = 8192


def evaluate(
    data_path: Path,
    model_dir: Path,
    meta_path: Path,
    out_path: Path,
    glob_pattern: str = "*.pth",
    max_models: int = 0,
    device: str = "auto",
) -> Dict:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    y_mean = float(meta["scaler_y_mean"])
    y_scale = float(meta["scaler_y_scale"])
    groups_index = build_groups_index(meta["X_features"], logger=lambda _m: None)

    print(f"[eval] датасет: {data_path}")
    dataset = torch.load(data_path, map_location="cpu")
    x_test = dataset["X_test"].numpy().astype(np.float64)
    y_test_norm = dataset["y_test"].numpy().reshape(-1).astype(np.float64)
    y_true = y_test_norm * y_scale + y_mean
    print(f"[eval] тест: {x_test.shape[0]} строк, {x_test.shape[1]} признаков")

    paths = discover_model_paths(model_dir, glob_pattern)
    if not paths:
        raise SystemExit(f"в {model_dir} не найдено ни одной модели по маске {glob_pattern}")
    if max_models > 0:
        paths = paths[:max_models]
    print(f"[eval] моделей: {len(paths)}")

    n_rows = x_test.shape[0]
    n_models = len(paths)
    sum_pred = np.zeros(n_rows, dtype=np.float64)
    sum_sq = np.zeros(n_rows, dtype=np.float64)
    per_model: Dict[str, Dict] = {}

    for index, path in enumerate(paths, 1):
        model = load_model(path, device, logger=lambda _m: None)
        model_pred = np.empty(n_rows, dtype=np.float64)

        for start in range(0, n_rows, BATCH):
            chunk = x_test[start:start + BATCH]
            model_pred[start:start + BATCH] = predict_sqm(
                model, chunk, groups_index, y_mean, y_scale
            )

        mae = float(np.mean(np.abs(model_pred - y_true)))
        rmse = float(np.sqrt(np.mean((model_pred - y_true) ** 2)))
        bias = float(np.mean(model_pred - y_true))
        per_model[path.name] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "bias": round(bias, 4),
            "mae_from_filename": parse_mae_from_filename(path),
        }

        sum_pred += model_pred
        sum_sq += model_pred ** 2
        print(f"[eval] {index:02d}/{n_models} {path.name}: MAE={mae:.4f} RMSE={rmse:.4f}")

    ensemble_pred = sum_pred / n_models
    variance = np.maximum(sum_sq / n_models - ensemble_pred ** 2, 0.0)
    ensemble_std = float(np.sqrt(variance.mean()))
    ensemble_mae = float(np.mean(np.abs(ensemble_pred - y_true)))
    ensemble_rmse = float(np.sqrt(np.mean((ensemble_pred - y_true) ** 2)))
    ensemble_bias = float(np.mean(ensemble_pred - y_true))

    result = {
        "mae_ensemble": round(ensemble_mae, 4),
        "rmse_ensemble": round(ensemble_rmse, 4),
        "bias_ensemble": round(ensemble_bias, 4),
        "mae_ensemble_std": round(ensemble_std, 4),
        "n_models": n_models,
        "n_test": int(n_rows),
        "mae_individual_mean": round(
            float(np.mean([v["mae"] for v in per_model.values()])), 4
        ),
        "mae_individual_min": round(min(v["mae"] for v in per_model.values()), 4),
        "mae_individual_max": round(max(v["mae"] for v in per_model.values()), 4),
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(data_path),
        "model_dir": str(model_dir),
        "models": per_model,
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 58)
    print(f"MAE отдельной модели: {result['mae_individual_min']:.3f} .. "
          f"{result['mae_individual_max']:.3f} (среднее {result['mae_individual_mean']:.3f})")
    print(f"MAE АНСАМБЛЯ ({n_models} моделей): {result['mae_ensemble']:.4f} mag/arcsec^2")
    print(f"RMSE ансамбля: {result['rmse_ensemble']:.4f} | смещение: {result['bias_ensemble']:+.4f}")
    print(f"Сохранено: {out_path}")
    print("=" * 58)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="MAE ансамбля на тестовом сплите")
    parser.add_argument("--data", default=str(CONFIG["dataset_pt"]), help="sqm_nowcasting_dataset.pt")
    parser.add_argument("--model-dir", default=str(CONFIG["model_dir"]), help="папка с *.pth")
    parser.add_argument("--meta", default=str(CONFIG["meta_json"]), help="meta.json")
    parser.add_argument("--out", default=str(CONFIG["metrics_json"]), help="куда записать JSON")
    parser.add_argument("--glob", default=CONFIG["model_glob"], help="маска файлов моделей")
    parser.add_argument("--max-models", type=int, default=int(CONFIG["max_models"]), help="0 = все")
    parser.add_argument("--device", default=CONFIG["device"], help="auto | cpu | cuda")
    args = parser.parse_args(argv)

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Нет файла датасета: {data_path}\n"
              f"Задай путь через --data или SQM_DATASET_PT", file=sys.stderr)
        return 2

    evaluate(
        data_path=data_path,
        model_dir=Path(args.model_dir),
        meta_path=Path(args.meta),
        out_path=Path(args.out),
        glob_pattern=args.glob,
        max_models=args.max_models,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
