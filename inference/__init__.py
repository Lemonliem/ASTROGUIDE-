"""
Production-инференс модели предсказания яркости ночного неба (SQM, mag/arcsec^2).

Пайплайн: запрос (lat, lon, дата) -> сбор погоды / астрономии / NTL / снега / F10.7
-> сборка признаков (как при обучении) -> нормализация -> модель -> 5 значений SQM
(текущий час и +1..+4 часа).

Модули:
    config      - вся конфигурация и пути (переопределяется переменными окружения)
    net         - HTTP-сессия, повторы, rate-limit
    geo         - рельеф (OpenTopoData или локальный GeoTIFF) и угол закрытия горизонта
    astronomy   - признаки Солнца/Луны/Галактики через astropy
    weather     - Open-Meteo (погода + AOD) и суточные агрегаты
    ntl         - VNP46A2 (световое загрязнение) + автодозагрузка тайлов
    snow        - MOD10A1F (доля снега) + автодозагрузка
    f107        - солнечный поток F10.7 с лагом 4 дня
    model       - архитектура MultiInputSQM, автопостроение из state_dict, predict
    features    - сборка матрицы признаков ровно в порядке meta['X_features']
    pipeline    - оркестратор (SQMPredictor)

[ИЗМЕНЕНО] Ленивый импорт: `import inference.model` не тянет astropy/h5py/pyhdf.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import CONFIG

__all__ = ["CONFIG", "SQMPredictor"]

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import SQMPredictor


def __getattr__(name: str) -> Any:
    if name == "SQMPredictor":
        from .pipeline import SQMPredictor

        return SQMPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
