"""
CLI-точка входа.

Примеры:
    python run_inference.py --lat 60.04284 --lon 30.42646
    python run_inference.py --lat 60.04284 --lon 30.42646 --date 2026-11-24
    python run_inference.py --request test_request.csv
    python run_inference.py --request test_request.csv --json-out out.json
    python run_inference.py --lat 55.75 --lon 37.61 --hours 0,1,2,3,4,5

Ансамбль: по умолчанию берутся ВСЕ *.pth из папки mod/ (см. inference/config.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from inference import CONFIG


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Предсказание яркости ночного неба (SQM)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lat", type=float, help="широта")
    source.add_argument("--request", help="CSV с колонками LDT,lat,lon")

    parser.add_argument("--lon", type=float, help="долгота (обязательно вместе с --lat)")
    parser.add_argument("--date", help="дата запроса (ISO8601), по умолчанию сегодня")
    parser.add_argument("--hours", help="прогнозируемые локальные часы, например 0,1,2,3,4")
    parser.add_argument("--model-dir", help="папка с моделями ансамбля (по умолчанию CONFIG['model_dir'])")
    parser.add_argument("--max-models", type=int, help="ограничить число моделей в ансамбле")
    parser.add_argument("--model", help="одна модель .pth (если ансамбль не нужен)")
    parser.add_argument("--meta", help="путь к meta.json (по умолчанию из CONFIG)")
    parser.add_argument("--json-out", help="сохранить результат в JSON")
    parser.add_argument("--quiet", action="store_true", help="без отладочных сообщений")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.lat is not None and args.lon is None:
        print("Ошибка: вместе с --lat нужен --lon", file=sys.stderr)
        return 2

    cfg = dict(CONFIG)
    if args.model:
        # одна конкретная модель: отключаем автопоиск ансамбля
        cfg["model_dir"] = Path(args.model).parent
        cfg["model_glob"] = Path(args.model).name
    if args.model_dir:
        cfg["model_dir"] = Path(args.model_dir)
    if args.max_models is not None:
        cfg["max_models"] = int(args.max_models)
    if args.meta:
        cfg["meta_json"] = Path(args.meta)

    logger = (lambda _message: None) if args.quiet else print
    hours = [int(h) for h in args.hours.split(",")] if args.hours else None

    # [ИЗМЕНЕНО] тяжёлые зависимости (astropy/h5py/torch) импортируются только здесь,
    # поэтому `--help` и проверка аргументов работают даже без них.
    from inference import SQMPredictor

    predictor = SQMPredictor(cfg, logger=logger)

    metrics = predictor.model_metrics()
    if not args.quiet:
        print(
            f"Ансамбль: {metrics['n_models']} модел(ей) | "
            f"MAE отдельной: {_fmt(metrics['mae_individual_min'])}..{_fmt(metrics['mae_individual_max'])} | "
            f"MAE ансамбля: {_fmt(metrics['mae_ensemble'])} mag/arcsec^2 "
            f"({metrics['mae_source']})"
        )
        print()

    if args.request:
        table = predictor.predict_from_csv(args.request, prediction_hours=hours)
    else:
        table = predictor.predict(args.lat, args.lon, request_date=args.date, prediction_hours=hours)

    if table.empty:
        print("Не удалось получить ни одного предсказания", file=sys.stderr)
        return 1

    display = table.copy()
    display["ldt"] = display["ldt"].astype(str)
    display["utc"] = display["utc"].astype(str)
    print(display.to_string(index=False))

    if not args.quiet:
        best = table.loc[table["sqm_pred"].idxmax()]
        worst = table.loc[table["sqm_pred"].idxmin()]
        print(
            f"\nЛучший час: {int(best['hour_local']):02d}:00 -> {best['sqm_pred']:.3f} mag/arcsec^2 | "
            f"худший: {int(worst['hour_local']):02d}:00 -> {worst['sqm_pred']:.3f}"
        )

    if args.json_out:
        payload = json.loads(display.to_json(orient="records", force_ascii=False))
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nСохранено: {args.json_out}")

    return 0


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
