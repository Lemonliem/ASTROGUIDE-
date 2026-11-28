"""
Единая конфигурация инференса.

Все пути можно переопределить переменными окружения (SQM_*), чтобы не править код
при деплое. Значения по умолчанию совпадают с теми, что использовались при обучении
(см. backFull.py / modelV2_multi.py).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _path(env_var: str, default) -> Path:
    raw = os.environ.get(env_var)
    return Path(raw).expanduser() if raw else Path(default)


CONFIG = {
    # ==========================================================
    # 1. АРТЕФАКТЫ МОДЕЛИ
    # ==========================================================
    "meta_json": _path("SQM_META_JSON", PROJECT_ROOT / "sqm_nowcasting_meta.json"),

    # --- АНСАМБЛЬ (mod/: 33 модели, обученные на разных seed) ---
    # Папка с весами. Все *.pth внутри автоматически попадут в ансамбль.
    "model_dir": _path("SQM_MODEL_DIR", PROJECT_ROOT / "mod"),
    "model_glob": os.environ.get("SQM_MODEL_GLOB", "*.pth"),
    # 0 = брать все модели. Иначе берутся лучшие по MAE из имени файла.
    "max_models": int(os.environ.get("SQM_MAX_MODELS", "0") or 0),
    # Одна модель - резерв, если в model_dir ничего не нашлось
    "model_path": _path("SQM_MODEL_PATH", PROJECT_ROOT / "models" / "multi_input_best.pth"),
    # Метрики, посчитанные scripts/evaluate_ensemble.py (MAE ансамбля на тесте)
    "metrics_json": _path("SQM_METRICS_JSON", PROJECT_ROOT / "ensemble_metrics.json"),
    # Тестовый сплит для scripts/evaluate_ensemble.py
    "dataset_pt": _path("SQM_DATASET_PT", r"F:\SQM\learn\v7\sqm_nowcasting_dataset.pt"),
    "device": os.environ.get("SQM_DEVICE", "auto"),          # auto | cpu | cuda

    # ==========================================================
    # 2. ЛОКАЛЬНЫЕ АРХИВЫ ДАННЫХ
    # ==========================================================
    # Структура VNP46A2: <dir>/<YYYYDDD>/*.h5  (как сохраняет pars_VNP46A2.py)
    "vnp46a2_dir": _path("SQM_VNP46A2_DIR", r"F:\INF\VNP46A2\vnp46a2_data"),
    "mod10a1f_dir": _path("SQM_MOD10A1F_DIR", r"F:\INF\MOD10A1F\mod10a1f_data"),
    "f107_csv": _path("SQM_F107_CSV", r"F:\SQM\f10_7_obs_daily.csv"),
    "nasa_token_file": _path("SQM_NASA_TOKEN_FILE", PROJECT_ROOT / "fiels" / "tokenNASAdate.txt"),
    # Опционально: локальный DEM (GeoTIFF, EPSG:4326). Если задан - OpenTopoData не используется.
    "dem_tif": os.environ.get("SQM_DEM_TIF") or None,
    "cache_dir": _path("SQM_CACHE_DIR", PROJECT_ROOT / "cache"),

    # ==========================================================
    # 3. СЦЕНАРИЙ ЗАПРОСА
    # ==========================================================
    # Прогнозируем на текущий локальный час и +1..+4
    "prediction_hours": [0, 1, 2, 3, 4],
    # Часы локальной ночи, по которым считаются суточные агрегаты
    # (при обучении погода собиралась за 00..05 - см. pars_weather.py)
    "daily_agg_hours": [0, 1, 2, 3, 4, 5],
    # "utc_date_rows"  - как в backFull.py: агрегаты по UTC-дате среди ночных строк
    # "local_night"    - агрегаты по всей локальной ночи (физичнее, но не совпадает с обучением)
    "daily_agg_mode": "utc_date_rows",

    # ==========================================================
    # 4. ЛАГИ ОБЛАЧНОСТИ
    # ==========================================================
    "lag_cloud_cols": ["cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"],
    # "real"  - для 00:00 берём реальные данные за 23:00 (докачиваем их)
    # "noise" - как в обучении для полуночи: текущее значение + шум
    "lag_midnight_mode": os.environ.get("SQM_LAG_MIDNIGHT_MODE", "real"),
    "lag_noise_std": 5.0,        # CONFIG['noise_std'] из backFull.py
    "lag_noise_seed": 42,

    # ==========================================================
    # 5. NTL (VNP46A2)
    # ==========================================================
    "ntl": {
        "tile_dim": 2400,
        "pixel_size_km": 0.5,
        # [ИСПРАВЛЕНО] квадратные окна: 3x3 px, 21x21 px (~10.5 км), 61x61 px (~30.5 км)
        "window_half": {"3x3": 1, "10km": 10, "30km": 30},
        "dw_sigma_km": 3.0,          # exp(-dist/3.0) из backFull.py
        "flag_good_max": 5,
        "qual_nodata": 255,
        "n_recent": 3,
        "n_window": 15,
        # [ИЗМЕНЕНО] отсечка служебных значений _FillValue (иначе они попадают в статистику)
        "fill_value_cutoff": 65000.0,
        "sds_ntl": "Gap_Filled_DNB_BRDF-Corrected_NTL",
        "sds_qual": "Mandatory_Quality_Flag",
        "auto_download": True,
        "max_auto_download_files": 40,
        "download_workers": 4,
        "download_retries": 3,
    },

    # ==========================================================
    # 6. СНЕГ (MOD10A1F)
    # ==========================================================
    "snow": {
        "days_back": [1, 2, 3],
        "auto_download": True,
        "concept_id": "C3028765772-NSIDC_CPRD",
        # backFull.py читал CGF_NDSI_Snow_Cover, snow_pars_MODIS.py - NDSI_Snow_Cover
        "sds_candidates": ["CGF_NDSI_Snow_Cover", "NDSI_Snow_Cover"],
        "download_retries": 2,
    },

    # ==========================================================
    # 7. F10.7
    # ==========================================================
    "f107_lag_days": 4,

    # ==========================================================
    # 8. ВНЕШНИЕ API
    # ==========================================================
    "opentopodata_url": os.environ.get("SQM_TOPO_URL", "https://api.opentopodata.org/v1/srtm30m"),
    "topo_batch_size": 100,       # лимит OpenTopoData
    "topo_min_interval": 1.1,     # 1 запрос/сек
    "topo_max_dist_km": 10.0,
    "topo_step_km": 1.0,
    "elevation_fallback": 6.0,    # как в backFull.py

    # [ИСПРАВЛЕНО] только ПРОГНОЗНЫЕ модели Open-Meteo.
    # Реанаализ (archive-api.open-meteo.com) НЕ используется.
    "weather_url": "https://api.open-meteo.com/v1/forecast",
    "weather_url_fallbacks": [
        # архив именно ПРОГНОЗНЫХ прогонов (не реанализ): нужен, если дата уже в прошлом
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
    ],
    "air_url": "https://air-quality-api.open-meteo.com/v1/air-quality",
    "weather_timeout": 60,
    "http_attempts": 4,

    "cmr_url": "https://cmr.earthdata.nasa.gov/search/granules.json",
    "cmr_page_size": 2000,
}

WEATHER_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "precipitation", "snowfall",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "wind_speed_10m", "surface_pressure",
]
AIR_VARS = ["aerosol_optical_depth"]
