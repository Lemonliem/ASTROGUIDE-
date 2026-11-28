"""
КОНФИГУРАЦИЯ scripts/batch_predict.py
=====================================

Меняй значения ЗДЕСЬ и запускай скрипт без аргументов (кнопка Run / Shift+F10 в IDE):

    python scripts/batch_predict.py

Правила:
  * всё, что нужно скрипту (пути, параметры, режимы), лежит в BATCH_CONFIG ниже;
  * CLI-аргументы по-прежнему работают и ПЕРЕКРЫВАЮТ значения отсюда;
  * можно вынести конфиг в JSON и передать `--config my.json`
    (JSON мержится поверх BATCH_CONFIG);
  * `python scripts/batch_predict.py --print-config` покажет итоговые настройки.

Проверка синтаксиса: python -m compileall scripts/batch_config.py
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BATCH_CONFIG = {
    # =====================================================================
    # 1. ВХОД / ВЫХОД
    # =====================================================================
    # Входной CSV: колонки lat, lon, UTC, LDT, SQM (SQM необязателен)
    # Сейчас указан файл-пример, чтобы кнопка Run работала сразу.
    # ЗАМЕНИ на свой файл (или передай --input путь.csv).
    "input": r'F:\SQM\unihedron\sqm_erf_2024_2026_LASTvers1738.csv',
    # Выходной CSV: те же колонки + все признаки модели + SQM_pred + sqm_std
    "output": r'F:\SQM\unihedron\ERF_dataset_26pointTEST.csv',
    # Куда сохранить метрики (MAE/RMSE/bias). "" - не сохранять
    "summary_json": r'F:\SQM\unihedron\summary.json',

    # =====================================================================
    # 2. ИМЕНА КОЛОНОК ВХОДНОГО CSV
    # =====================================================================
    # "" = определить автоматически (lat/latitude, lon/lng, utc, ldt/local, sqm)
    "lat_col": "lat",
    "lon_col": "lon",
    "utc_col": "UTC",
    "ldt_col": "LDT",
    "sqm_col": "SQM",

    # =====================================================================
    # 3. МОДЕЛЬ
    # =====================================================================
    # Папка с весами ансамбля. Все *.pth внутри попадут в ансамбль
    "model_dir": str(PROJECT_ROOT / "mod"),
    # 0 = все модели; N > 0 = N лучших по MAE из имени файла
    "max_models": 0,
    "meta": str(PROJECT_ROOT / "sqm_nowcasting_meta.json"),
    # auto | cpu | cuda
    "device": "auto",

    # =====================================================================
    # 4. ПУТИ К ДАННЫМ
    # =====================================================================
    # VNP46A2: <dir>/<YYYYDDD>/*.h5  (структура как у pars_VNP46A2.py)
    "vnp46a2_dir": r"F:\INF\VNP46A2\vnp46a2_data",
    # MOD10A1F: <dir>/MOD10A1F.A<YYYYDDD>.hXXvYY.*.hdf
    "mod10a1f_dir": r"F:\INF\MOD10A1F\mod10a1f_data",
    # F10.7 (колонки date, obs_F10_7)
    "f107_csv": r"F:\SQM\f10_7_obs_daily.csv",
    # Токен Earthdata (LAADS) - нужен для дозагрузки VNP46A2
    "nasa_token_file": str(PROJECT_ROOT / "fiels" / "tokenNASAdate.txt"),
    # Локальный DEM GeoTIFF (EPSG:4326). "" = использовать OpenTopoData
    "dem_tif": "",
    "cache_dir": r"F:\INF\cache",

    # =====================================================================
    # 5. ДОЗАГРУЗКА ГРАНУЛ (файлы НЕ удаляются)
    # =====================================================================
    # True = не скачивать ничего (отсутствующие признаки уйдут в среднее по обучению)
    "no_download": False,
    # Лимит файлов на одну пару (точка, дата). 0 = без лимита
    "max_downloads": 0,
    # Потоков на скачивание
    "download_workers": 5,

    # =====================================================================
    # 6. ГОРИЗОНТ ЛУНЫ (угол закрытия рельефом)
    # =====================================================================
    # auto | exact | profile | off
    #   exact   - точный азимут Луны для каждой строки (как при обучении), медленно
    #   profile - профиль по кругу азимутов 1 раз на точку, потом интерполяция
    #   auto    - exact, если на точку <= порога строк, иначе profile
    #   off     - горизонт = 0.0
    "horizon_mode": "exact",
    "horizon_profile_threshold": 60,
    # Шаг азимута для режима profile, град (2.0 -> 180 направлений)
    "horizon_step_deg": 2.0,
    # Параметры профиля рельефа
    "topo_max_dist_km": 10.0,
    "topo_step_km": 1.0,

    # =====================================================================
    # 7. ПРИЗНАКИ И ВРЕМЯ
    # =====================================================================
    # Часы ЛОКАЛЬНОЙ ночи для суточных агрегатов (daily_*)
    "daily_agg_hours": [0, 1, 2, 3, 4, 5],
    # utc_date_rows (как при обучении) | local_night
    "daily_agg_mode": "utc_date_rows",
    # Колонки облачности, для которых строится лаг на 1 час назад
    "lag_cloud_cols": [
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_mid",
        "cloud_cover_high",
    ],
    # Если данных за предыдущий час нет: текущее значение + N(0, std), как при обучении
    "lag_noise_std": 5.0,
    "lag_noise_seed": 42,
    # Приведение UTC к часу для запроса погоды: floor | nearest
    "round_utc_to_hour": "floor",
    # Высота точки, если рельеф недоступен, м
    "elevation_fallback": 6.0,

    # =====================================================================
    # 8. ВНЕШНИЕ API
    # =====================================================================
    # Только ПРОГНОЗНЫЕ модели Open-Meteo (реанализ не используется)
    "weather_url": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "weather_url_fallbacks": [
        "https://api.open-meteo.com/v1/forecast"
    ],
    "air_url": "https://air-quality-api.open-meteo.com/v1/air-quality",
    "opentopodata_url": "https://api.opentopodata.org/v1/srtm30m",
    "cmr_url": "https://cmr.earthdata.nasa.gov/search/granules.json",
    "cmr_page_size": 2000,
    "http_attempts": 4,
    "weather_timeout": 60,
    # Лимиты OpenTopoData: 100 точек за запрос, 1 запрос/сек
    "topo_batch_size": 100,
    "topo_min_interval": 1.1,

    # =====================================================================
    # 9. ПРОЧЕЕ
    # =====================================================================
    # 0 = обработать все строки; N > 0 = только первые N (для отладки)
    "limit": 0,
    "no_progress": False,
    "quiet": False,
}
