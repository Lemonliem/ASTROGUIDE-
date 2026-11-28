"""
Ансамбль моделей MultiInputSQM.

Зачем: в mod/ лежат 33 модели, обученные с разными seed (Test MAE 0.506..0.522).
Усреднение их предсказаний снижает дисперсию и даёт более устойчивый SQM.
Дополнительно ансамбль отдаёт стандартное отклонение между моделями - это
естественная оценка неопределённости предсказания.

MAE:
  * per-model MAE берётся из имени файла (multi_input..._testMAE0.511.pth);
  * MAE ансамбля НЕ вычисляется из них (это было бы некорректно) - он считается
    один раз офлайн на тестовом сплите скриптом scripts/evaluate_ensemble.py
    и читается из ensemble_metrics.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import CONFIG

# [ВАЖНО] torch импортируется лениво: preview_metrics() (карточка MAE на сайте)
# работает без загрузки весов и без torch.
_MAE_RE = re.compile(r"testMAE([0-9]*\.?[0-9]+)", re.IGNORECASE)


# ---------------------------------------------------------------- discovery
def parse_mae_from_filename(path) -> Optional[float]:
    """Достаёт Test MAE из имени вида multi_input..._testMAE0.511.pth."""
    match = _MAE_RE.search(Path(path).name)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def discover_model_paths(model_dir, pattern: str = "*.pth") -> List[Path]:
    """Все веса в папке, отсортированные от лучшего MAE к худшему."""
    root = Path(model_dir)
    if not root.is_dir():
        return []
    paths = [p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() == ".pth"]
    return sorted(paths, key=lambda p: (parse_mae_from_filename(p) or float("inf"), p.name))


# ------------------------------------------------------------------ метрики
def preview_metrics(cfg: Optional[dict] = None) -> Dict:
    """
    Быстрая сводка по ансамблю БЕЗ загрузки весов (для веб-интерфейса).
    Читает имена файлов + ensemble_metrics.json.
    """
    cfg = cfg or CONFIG
    paths = discover_model_paths(cfg["model_dir"], cfg["model_glob"])
    if not paths and cfg.get("model_path") and Path(cfg["model_path"]).exists():
        paths = [Path(cfg["model_path"])]

    individual = [m for m in (parse_mae_from_filename(p) for p in paths) if m is not None]
    stored = _read_metrics_file(cfg.get("metrics_json"))

    return {
        "n_models": len(paths),
        "mae_individual_mean": float(np.mean(individual)) if individual else None,
        "mae_individual_min": float(np.min(individual)) if individual else None,
        "mae_individual_max": float(np.max(individual)) if individual else None,
        "mae_ensemble": stored.get("mae_ensemble"),
        "mae_ensemble_std": stored.get("mae_ensemble_std"),
        "mae_ensemble_n_test": stored.get("n_test"),
        "mae_ensemble_evaluated_at": stored.get("evaluated_at"),
        "mae_source": "ensemble_metrics.json" if stored.get("mae_ensemble") is not None
                      else ("filename" if individual else None),
        "model_dir": str(cfg["model_dir"]),
    }


def _read_metrics_file(path) -> Dict:
    if not path:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


# ----------------------------------------------------------------- ансамбль
class EnsemblePredictor:
    """Держит несколько моделей и усредняет их выход."""

    def __init__(
        self,
        models: Sequence["object"],
        paths: Sequence[Path],
        metrics: Optional[Dict] = None,
        logger: Callable[[str], None] = print,
    ):
        if not models:
            raise ValueError("пустой ансамбль")
        self.models = list(models)
        self.paths = list(paths)
        self.log = logger
        self._stored = metrics or {}
        self.per_model_mae = {p.name: parse_mae_from_filename(p) for p in self.paths}

    # ------------------------------------------------------------ свойства
    @property
    def size(self) -> int:
        return len(self.models)

    def metrics(self) -> Dict:
        individual = [v for v in self.per_model_mae.values() if v is not None]
        stored = self._stored
        return {
            "n_models": self.size,
            "mae_individual_mean": float(np.mean(individual)) if individual else None,
            "mae_individual_min": float(np.min(individual)) if individual else None,
            "mae_individual_max": float(np.max(individual)) if individual else None,
            "mae_ensemble": stored.get("mae_ensemble"),
            "mae_ensemble_std": stored.get("mae_ensemble_std"),
            "mae_ensemble_n_test": stored.get("n_test"),
            "mae_ensemble_evaluated_at": stored.get("evaluated_at"),
            "mae_source": "ensemble_metrics.json" if stored.get("mae_ensemble") is not None
                          else ("filename" if individual else None),
            "models": dict(sorted(
                self.per_model_mae.items(), key=lambda kv: kv[1] if kv[1] is not None else 9e9
            )),
        }

    # ---------------------------------------------------------- предсказание
    def predict(
        self,
        x_scaled: np.ndarray,
        groups_index: Dict[str, List[int]],
        y_mean: float,
        y_scale: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Возвращает (среднее по ансамблю, стандартное отклонение между моделями)."""
        from .model import predict_sqm  # ленивый импорт torch

        predictions = np.vstack([
            predict_sqm(model, x_scaled, groups_index, y_mean, y_scale)
            for model in self.models
        ])
        if predictions.shape[0] == 1:
            return predictions[0], np.zeros(predictions.shape[1], dtype=float)
        return predictions.mean(axis=0), predictions.std(axis=0, ddof=0)


def load_ensemble(cfg: Optional[dict] = None, logger: Callable[[str], None] = print) -> EnsemblePredictor:
    """Загружает все модели из cfg['model_dir'] (или одну из cfg['model_path'])."""
    from .model import load_model, resolve_device  # ленивый импорт torch

    cfg = cfg or CONFIG

    paths = discover_model_paths(cfg["model_dir"], cfg["model_glob"])
    if not paths:
        fallback = Path(cfg["model_path"])
        if fallback.exists():
            logger(f"[ensemble] в {cfg['model_dir']} нет *.pth - беру одну модель {fallback.name}")
            paths = [fallback]
    if not paths:
        raise FileNotFoundError(
            f"не найдено ни одной модели: ни в {cfg['model_dir']}, ни по пути {cfg['model_path']}"
        )

    max_models = int(cfg.get("max_models") or 0)
    if max_models > 0 and len(paths) > max_models:
        logger(f"[ensemble] ограничиваю ансамбль: {max_models} из {len(paths)} моделей (по MAE)")
        paths = paths[:max_models]

    device = resolve_device(cfg.get("device", "auto"))
    models = [load_model(path, str(device), logger) for path in paths]

    stored = _read_metrics_file(cfg.get("metrics_json"))
    ensemble = EnsemblePredictor(models, paths, stored, logger)

    info = ensemble.metrics()
    logger(
        f"[ensemble] моделей: {info['n_models']} | MAE отдельной: "
        f"{_fmt(info['mae_individual_min'])}..{_fmt(info['mae_individual_max'])} | "
        f"MAE ансамбля: {_fmt(info['mae_ensemble'])} ({info['mae_source']})"
    )
    if info["mae_ensemble"] is None:
        logger(
            "[ensemble] MAE ансамбля не посчитан. Запусти "
            "scripts/evaluate_ensemble.py --out ensemble_metrics.json"
        )
    return ensemble


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"
