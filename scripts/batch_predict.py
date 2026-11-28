"""
Пакетный инференс SQM по CSV-файлу.

ЗАПУСК (без аргументов - все настройки берутся из scripts/batch_config.py):

    python scripts/batch_predict.py

Или с переопределением:

    python scripts/batch_predict.py --input in.csv --output out.csv
    python scripts/batch_predict.py --config my.json          # JSON поверх batch_config.py
    python scripts/batch_predict.py --print-config            # показать итоговые настройки
    python scripts/batch_predict.py --limit 20 --horizon-mode exact

ВХОД:  CSV с колонками lat, lon, UTC, LDT, SQM
       * SQM необязателен (нужен только для расчёта метрик);
       * LDT/UTC - достаточно одной, вторая выводится по часовому поясу точки;
       * время НЕ обязано быть в окне 00..05 - берётся ровно указанное.

ВЫХОД: те же колонки + все признаки из meta['X_features'] (сырые, до нормализации)
       + SQM_pred (среднее по ансамблю) + sqm_std (разброс между моделями).

ЛОГИКА
  * Астрономия (Солнце, Луна, фаза, воздушная масса, галактическая широта) - точно
    на указанный UTC.
  * Погода (Open-Meteo forecast + AOD) - на час указанного UTC; для лага облачности
    запрашивается реальный предыдущий час (UTC-1h).
  * Суточные агрегаты (daily_*) - по локальной ночи 00..05 даты LDT, раскладка по UTC-дате.
  * NTL (VNP46A2) и снег (MOD10A1F) - по дате LDT (если она в будущем, берётся сегодня).
    Отсутствующие гранулы СКАЧИВАЮТСЯ в те же подпапки INF/... и НЕ удаляются.
  * F10.7 - с лагом 4 дня от даты LDT.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# пути: пакет inference и локальный конфиг лежат рядом с проектом
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:  # обычный запуск: python scripts/batch_predict.py
    from batch_config import BATCH_CONFIG
except ImportError:  # запуск как модуль: python -m scripts.batch_predict
    from scripts.batch_config import BATCH_CONFIG  # type: ignore

from inference.astronomy import ASTRO_COLUMNS, apply_moon_horizon, compute_astronomy  # noqa: E402
from inference.config import CONFIG, WEATHER_VARS  # noqa: E402
from inference.ensemble import load_ensemble  # noqa: E402
from inference.features import build_model_input  # noqa: E402
from inference.f107 import F107Provider  # noqa: E402
from inference.geo import TopoProvider  # noqa: E402
from inference.model import build_groups_index  # noqa: E402
from inference.ntl import NTLProvider  # noqa: E402
from inference.snow import SnowProvider  # noqa: E402
from inference.weather import build_daily_aggregates, fetch_hourly_weather  # noqa: E402

DAILY_COLUMNS = [
    "daily_cloud_cover_mean",
    "daily_cloud_cover_low_mean",
    "daily_cloud_cover_mid_mean",
    "daily_temp_max",
    "daily_snowfall_mean",
    "daily_aod_mean",
]

EXTRA_WEATHER_COLUMNS = [*WEATHER_VARS, "aerosol_optical_depth"]


# ===========================================================================
# Прогресс-бар: tqdm, а если его нет - простой текстовый
# ===========================================================================
class _SimpleBar:
    """Минимальная замена tqdm.update()/set_postfix_str()/close()."""

    def __init__(self, total: int, desc: str = "", width: int = 28, stream=None):
        self.total = max(int(total), 0)
        self.desc = desc
        self.width = width
        self.stream = stream or sys.stderr
        self.n = 0
        self.postfix = ""
        self._render()

    def _render(self) -> None:
        total = self.total or 1
        ratio = min(self.n / total, 1.0)
        filled = int(self.width * ratio)
        bar = "#" * filled + "-" * (self.width - filled)
        line = f"{self.desc} |{bar}| {self.n}/{self.total}"
        if self.postfix:
            line += f"  {self.postfix}"
        self.stream.write("\r" + line[:160].ljust(161))
        self.stream.flush()

    def update(self, n: int = 1) -> None:
        self.n += int(n)
        self._render()

    def set_postfix_str(self, text: str) -> None:
        self.postfix = str(text)
        self._render()

    def close(self) -> None:
        self._render()
        self.stream.write("\n")
        self.stream.flush()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class _NullBar:
    def update(self, n: int = 1) -> None:
        pass

    def set_postfix_str(self, text: str) -> None:
        pass

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_bar(total: int, desc: str, enabled: bool = True):
    if not enabled or total <= 0:
        return _NullBar()
    try:
        from tqdm import tqdm  # type: ignore

        return tqdm(total=total, desc=desc, unit="шт", ncols=110, leave=True)
    except Exception:  # noqa: BLE001
        return _SimpleBar(total, desc)


# ===========================================================================
# Время и координаты
# ===========================================================================
def _to_utc(naive_local: pd.Timestamp, tz_name: str) -> pd.Timestamp:
    """Локальное naive-время -> UTC (устойчиво к переходам на летнее время)."""
    try:
        localized = naive_local.tz_localize(tz_name, ambiguous=True, nonexistent="shift_forward")
    except Exception:  # noqa: BLE001
        localized = naive_local.tz_localize("UTC")
    return localized.tz_convert("UTC")


class _TzResolver:
    def __init__(self):
        self._finder = None
        self._cache: Dict[Tuple[float, float], str] = {}

    def name_for(self, lat: float, lon: float) -> str:
        key = (round(float(lat), 3), round(float(lon), 3))
        if key in self._cache:
            return self._cache[key]
        if self._finder is None:
            try:
                from timezonefinder import TimezoneFinder

                self._finder = TimezoneFinder()
            except Exception:  # noqa: BLE001
                self._finder = False
        if self._finder:
            try:
                value = self._finder.timezone_at(lat=lat, lng=lon) or "UTC"
            except Exception:  # noqa: BLE001
                value = "UTC"
        else:
            value = "UTC"
        self._cache[key] = value
        return value


# ===========================================================================
# Чтение входного CSV
# ===========================================================================
def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lowered = {str(c).strip().lower(): c for c in columns}
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def read_input(path: Path, settings: dict) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    raw = pd.read_csv(path)
    if raw.empty:
        raise SystemExit(f"входной файл пуст: {path}")

    lat_col = settings.get("lat_col") or _pick_column(
        raw.columns, ["lat", "latitude", "широта"])
    lon_col = settings.get("lon_col") or _pick_column(
        raw.columns, ["lon", "lng", "longitude", "долгота"])
    utc_col = settings.get("utc_col") or _pick_column(
        raw.columns, ["utc", "datetime_utc", "time_utc", "utc_time"])
    ldt_col = settings.get("ldt_col") or _pick_column(
        raw.columns, ["ldt", "datetime_local", "time_local", "local"])
    sqm_col = settings.get("sqm_col") or _pick_column(
        raw.columns, ["sqm", "target", "y", "sqm_true"])

    if lat_col is None or lon_col is None:
        raise SystemExit(
            f"во входе не найдены колонки координат. Есть: {list(raw.columns)}. "
            f"Укажи их в batch_config.py (lat_col / lon_col) или через --lat-col / --lon-col"
        )
    if utc_col is None and ldt_col is None:
        raise SystemExit("нужна хотя бы одна колонка времени: UTC или LDT")

    mapping = {"lat": lat_col, "lon": lon_col, "utc": utc_col, "ldt": ldt_col, "sqm": sqm_col}
    return raw, mapping


def prepare_frame(raw: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> pd.DataFrame:
    """
    Возвращает frame только с валидными строками.
    Колонки: row_id, lat, lon, LDT, UTC, sqm, tz_name, point_key, ldt_date.
    Время названо LDT/UTC (заглавными), как того требует inference.features.
    row_id - исходный номер строки во входном CSV (для обратной сборки результата).
    """
    total = len(raw)
    lat = pd.to_numeric(raw[mapping["lat"]], errors="coerce").to_numpy(dtype=float)
    lon = pd.to_numeric(raw[mapping["lon"]], errors="coerce").to_numpy(dtype=float)

    utc = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    if mapping["utc"]:
        utc = pd.to_datetime(raw[mapping["utc"]], errors="coerce", format="mixed", utc=True)

    ldt = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    if mapping["ldt"]:
        parsed = pd.to_datetime(raw[mapping["ldt"]], errors="coerce", format="mixed")
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            parsed = parsed.dt.tz_localize(None)      # оставляем настенное время
        ldt = parsed

    sqm = pd.Series(np.nan, index=raw.index, dtype=float)
    if mapping["sqm"]:
        sqm = pd.to_numeric(raw[mapping["sqm"]], errors="coerce")

    frame = pd.DataFrame({
        "row_id": np.arange(total),
        "lat": lat,
        "lon": lon,
        "LDT": ldt,
        "UTC": utc,
        "sqm": sqm,
    })

    valid = (
        np.isfinite(frame["lat"]) & np.isfinite(frame["lon"])
        & frame["lat"].between(-90, 90) & frame["lon"].between(-180, 180)
        & (frame["LDT"].notna() | frame["UTC"].notna())
    )
    invalid_count = int((~valid).sum())
    if invalid_count:
        print(f"[warn] пропускаю {invalid_count} строк с некорректными координатами/временем")

    frame = frame[valid].reset_index(drop=True)
    if frame.empty:
        raise SystemExit("после валидации не осталось ни одной строки")

    # --- восстановление отсутствующего времени по часовому поясу точки ---
    tz = _TzResolver()
    tz_names: List[str] = []
    need_tz = frame["UTC"].isna() | frame["LDT"].isna()
    for index, row in frame.iterrows():
        tz_name = tz.name_for(row["lat"], row["lon"]) if bool(need_tz.iloc[index]) else ""
        tz_names.append(tz_name)

        if pd.isna(row["LDT"]) and pd.notna(row["UTC"]):
            frame.at[index, "LDT"] = row["UTC"].tz_convert(tz_name).tz_localize(None)
        elif pd.isna(row["UTC"]) and pd.notna(row["LDT"]):
            frame.at[index, "UTC"] = _to_utc(row["LDT"], tz_name)

    frame["tz_name"] = tz_names
    frame["point_key"] = [f"{la:.5f}_{lo:.5f}" for la, lo in zip(frame["lat"], frame["lon"])]
    frame["ldt_date"] = frame["LDT"].dt.date
    return frame


# ===========================================================================
# Горизонт Луны: профиль по кругу азимутов
# ===========================================================================
def horizon_profile(
    topo: TopoProvider,
    lat: float,
    lon: float,
    station_elev: float,
    step_deg: float,
    max_dist_km: float,
    step_km: float,
) -> np.ndarray:
    """Профиль закрытия горизонта по всему кругу азимутов (градусы закрытия)."""
    azimuths = np.arange(0.0, 360.0, step_deg)
    distances = np.arange(step_km, max_dist_km + step_km, step_km)
    dist_m = distances * 1000.0
    cos_lat = math.cos(math.radians(lat))
    if abs(cos_lat) < 1e-6:
        return np.zeros(azimuths.size)

    points: List[Tuple[float, float]] = []
    for azimuth in azimuths:
        az_rad = math.radians(azimuth)
        dlat = (distances * math.cos(az_rad)) / 111.0
        dlon = (distances * math.sin(az_rad)) / (111.0 * cos_lat)
        points.extend(zip(lat + dlat, lon + dlon))

    values = topo.elevations(points)
    profile = np.zeros(azimuths.size, dtype=float)
    for index in range(azimuths.size):
        chunk = values[index * distances.size:(index + 1) * distances.size]
        if not chunk or all(v is None for v in chunk):
            continue
        heights = np.array([station_elev if v is None else v for v in chunk], dtype=float)
        if heights.size != dist_m.size:
            continue
        profile[index] = float(np.max(np.degrees(np.arctan2(heights - station_elev, dist_m))))
    return profile


# ===========================================================================
# Сборка runtime-конфигурации из BATCH_CONFIG
# ===========================================================================
def build_runtime_config(settings: dict) -> dict:
    """Переносит настройки скрипта в конфиг библиотеки inference."""
    cfg = dict(CONFIG)

    cfg["meta_json"] = Path(settings["meta"])
    cfg["model_dir"] = Path(settings["model_dir"])
    cfg["max_models"] = int(settings.get("max_models") or 0)
    cfg["device"] = str(settings.get("device") or "auto")

    cfg["vnp46a2_dir"] = Path(settings["vnp46a2_dir"])
    cfg["mod10a1f_dir"] = Path(settings["mod10a1f_dir"])
    cfg["f107_csv"] = Path(settings["f107_csv"])
    cfg["nasa_token_file"] = Path(settings["nasa_token_file"])
    cfg["dem_tif"] = settings.get("dem_tif") or None
    cfg["cache_dir"] = Path(settings["cache_dir"])

    cfg["daily_agg_hours"] = list(settings["daily_agg_hours"])
    cfg["daily_agg_mode"] = str(settings["daily_agg_mode"])
    cfg["lag_cloud_cols"] = list(settings["lag_cloud_cols"])
    cfg["lag_noise_std"] = float(settings["lag_noise_std"])
    cfg["lag_noise_seed"] = int(settings["lag_noise_seed"])
    cfg["elevation_fallback"] = float(settings["elevation_fallback"])

    cfg["topo_max_dist_km"] = float(settings["topo_max_dist_km"])
    cfg["topo_step_km"] = float(settings["topo_step_km"])
    cfg["opentopodata_url"] = str(settings["opentopodata_url"])
    cfg["topo_batch_size"] = int(settings["topo_batch_size"])
    cfg["topo_min_interval"] = float(settings["topo_min_interval"])

    cfg["weather_url"] = str(settings["weather_url"])
    cfg["weather_url_fallbacks"] = list(settings["weather_url_fallbacks"])
    cfg["air_url"] = str(settings["air_url"])
    cfg["http_attempts"] = int(settings["http_attempts"])
    cfg["weather_timeout"] = float(settings["weather_timeout"])

    cfg["cmr_url"] = str(settings["cmr_url"])
    cfg["cmr_page_size"] = int(settings["cmr_page_size"])

    no_download = bool(settings.get("no_download"))

    ntl_cfg = dict(cfg["ntl"])
    ntl_cfg["auto_download"] = not no_download
    ntl_cfg["max_auto_download_files"] = int(settings.get("max_downloads") or 0) or 10_000
    ntl_cfg["download_workers"] = int(settings.get("download_workers") or 4)
    cfg["ntl"] = ntl_cfg

    snow_cfg = dict(cfg["snow"])
    snow_cfg["auto_download"] = not no_download
    cfg["snow"] = snow_cfg

    return cfg


# ===========================================================================
# Основной пайплайн
# ===========================================================================
def run(settings: dict) -> int:
    cfg = build_runtime_config(settings)
    logger = (lambda _m: None) if settings.get("quiet") else print
    show_progress = not settings.get("no_progress")
    limit = int(settings.get("limit") or 0)
    round_mode = str(settings.get("round_utc_to_hour") or "floor").lower()

    # ---------------------------------------------------------------- вход
    input_path = Path(settings["input"])
    if not input_path.exists():
        print(f"\n[ОШИБКА] нет входного файла: {input_path}", file=sys.stderr)
        print("Задай путь 'input' в scripts/batch_config.py "
              "или передай --input путь.csv\n", file=sys.stderr)
        return 2

    raw, mapping = read_input(input_path, settings)
    print(f"[in]  {input_path} — {len(raw)} строк")
    print(f"[in]  колонки: lat={mapping['lat']}, lon={mapping['lon']}, "
          f"UTC={mapping['utc']}, LDT={mapping['ldt']}, SQM={mapping['sqm']}")

    frame = prepare_frame(raw, mapping)
    if limit > 0:
        frame = frame.head(limit).copy()
        print(f"[in]  ограничение limit={limit}: обрабатываю {len(frame)} строк")

    print(f"[cfg] VNP46A2  : {cfg['vnp46a2_dir']}")
    print(f"[cfg] MOD10A1F : {cfg['mod10a1f_dir']}")
    print(f"[cfg] дозагрузка: {'ВЫКЛ' if settings.get('no_download') else 'ВКЛ'} "
          f"(лимит {cfg['ntl']['max_auto_download_files']} файлов на точку/дату)")
    print(f"[cfg] горизонт : {settings.get('horizon_mode')}")

    # ------------------------------------------------------------- модель
    meta_path = Path(cfg["meta_json"])
    if not meta_path.exists():
        print(f"[ОШИБКА] нет meta.json: {meta_path}", file=sys.stderr)
        return 2
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feature_names: List[str] = list(meta["X_features"])
    y_mean = float(meta["scaler_y_mean"])
    y_scale = float(meta["scaler_y_scale"])

    ensemble = load_ensemble(cfg, logger)
    groups_index = build_groups_index(feature_names, logger)

    # точка -> (lat, lon); берём из frame, а не из attrs (attrs не переживает .head())
    coords = (
        frame[["point_key", "lat", "lon"]]
        .drop_duplicates("point_key")
        .set_index("point_key")[["lat", "lon"]]
        .to_dict("index")
    )
    points = list(coords.keys())

    # часовой пояс нужен для окна суточных агрегатов (локальная ночь 00..05)
    tz_resolver = _TzResolver()
    point_tz = {
        key: tz_resolver.name_for(coords[key]["lat"], coords[key]["lon"]) for key in points
    }

    # ------------------------------------------------------------- рельеф
    topo = TopoProvider(cfg, logger)
    elevation: Dict[str, float] = {}
    print(f"[geo] высоты точек: {len(points)}")
    with make_bar(len(points), "высоты", show_progress) as bar:
        for key in points:
            elevation[key] = topo.elevation(coords[key]["lat"], coords[key]["lon"])
            bar.update(1)
    frame["elevation"] = frame["point_key"].map(elevation).astype(float)

    # -------------------------------------------------------------- погода
    frame["station_id"] = frame["point_key"]
    frame["is_prediction"] = True
    for column in EXTRA_WEATHER_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    for column in cfg["lag_cloud_cols"]:
        frame[f"{column}_lag1h"] = np.nan
    for column in DAILY_COLUMNS:
        frame[column] = np.nan

    groups = frame.groupby(["point_key", "ldt_date"], sort=False).indices
    print(f"[wx]  запросов погоды (точка x дата): {len(groups)}")

    night_hours = list(cfg["daily_agg_hours"])
    lag_columns = list(cfg["lag_cloud_cols"])
    rng = np.random.default_rng(int(cfg["lag_noise_seed"]))
    noise_std = float(cfg["lag_noise_std"])

    with make_bar(len(groups), "погода", show_progress) as bar:
        for (point_key, ldt_date), positions in groups.items():
            positions = np.asarray(positions)
            # [ВАЖНО] только служебные колонки: иначе merge с погодой даст
            # дубли имён (precipitation_x / precipitation_y и т.д.)
            sub = frame.loc[positions, ["row_id", "UTC"]].copy()
            lat = coords[point_key]["lat"]
            lon = coords[point_key]["lon"]
            tz_name = point_tz.get(point_key, "UTC")

            night_utc = [
                _to_utc(pd.Timestamp(ldt_date) + pd.Timedelta(hours=h), tz_name)
                for h in night_hours
            ]
            current = sub["UTC"]
            previous = current - pd.Timedelta(hours=1)

            start = min(min(previous), min(night_utc)).date()
            end = max(max(current), max(night_utc)).date()

            weather = fetch_hourly_weather(lat, lon, start, end, cfg, logger)
            bar.update(1)
            if weather.empty:
                bar.set_postfix_str(f"нет погоды {point_key} {ldt_date}")
                continue

            if round_mode == "nearest":
                sub["utc_hour"] = current.dt.round("h")
            else:
                sub["utc_hour"] = current.dt.floor("h")
            sub["prev_hour"] = sub["utc_hour"] - pd.Timedelta(hours=1)

            merged = sub.merge(weather, left_on="utc_hour", right_on="time", how="left")
            lag_table = weather[["time", *lag_columns]].rename(
                columns={"time": "prev_hour", **{c: f"{c}_lag1h" for c in lag_columns}}
            )
            merged = merged.merge(lag_table, on="prev_hour", how="left")

            # суточные агрегаты по локальной ночи 00..05
            night_rows = weather[weather["time"].isin(pd.DatetimeIndex(night_utc))].copy()
            daily = build_daily_aggregates(night_rows, cfg["daily_agg_mode"])
            if not daily.empty:
                merged["_date"] = merged["UTC"].dt.date
                merged = merged.merge(daily, left_on="_date", right_on="date", how="left")

            for column in EXTRA_WEATHER_COLUMNS:
                if column in merged.columns:
                    frame.loc[positions, column] = pd.to_numeric(
                        merged[column], errors="coerce"
                    ).to_numpy(dtype=float)
            for column in DAILY_COLUMNS:
                if column in merged.columns:
                    frame.loc[positions, column] = pd.to_numeric(
                        merged[column], errors="coerce"
                    ).to_numpy(dtype=float)
            for column in lag_columns:
                lag_name = f"{column}_lag1h"
                if lag_name in merged.columns:
                    frame.loc[positions, lag_name] = pd.to_numeric(
                        merged[lag_name], errors="coerce"
                    ).to_numpy(dtype=float)

    # -------------------------------------------------- лаги: шумовой фолбэк
    for column in lag_columns:
        lag_name = f"{column}_lag1h"
        missing = frame[lag_name].isna()
        count = int(missing.sum())
        if count:
            noise = rng.normal(0.0, noise_std, size=count)
            frame.loc[missing, lag_name] = (
                frame.loc[missing, column].to_numpy(dtype=float) + noise
            )
            if not settings.get("quiet"):
                print(f"[wx]  {lag_name}: {count} строк заполнено шумом "
                      f"(нет данных за предыдущий час)")
        frame[lag_name] = frame[lag_name].clip(0, 100)

    frame["precipitation"] = frame["precipitation"].fillna(0.0)
    frame["snowfall"] = frame["snowfall"].fillna(0.0)

    # ----------------------------------------------------------- астрономия
    for column in ASTRO_COLUMNS:
        frame[column] = np.nan
    print(f"[astro] расчёт для {len(frame)} строк")
    with make_bar(len(points), "астрономия", show_progress) as bar:
        for point_key, positions in frame.groupby("point_key", sort=False).indices.items():
            positions = np.asarray(positions)
            sub = frame.loc[positions]
            astro = compute_astronomy(
                sub["UTC"].tolist(),
                coords[point_key]["lat"],
                coords[point_key]["lon"],
                elevation[point_key],
            )
            for column in ASTRO_COLUMNS:
                frame.loc[positions, column] = astro[column].to_numpy(dtype=float)
            bar.update(1)

    # --------------------------------------------------------------- горизонт
    horizon = np.zeros(len(frame), dtype=float)
    mode = str(settings.get("horizon_mode") or "auto").lower()

    if mode == "off":
        print("[geo] горизонт Луны отключён -> 0.0")
    else:
        rows_per_point = frame.groupby("point_key").size()
        if mode == "auto":
            threshold = int(settings.get("horizon_profile_threshold") or 60)
            use_profile = bool((rows_per_point > threshold).any())
            mode = "profile" if use_profile else "exact"
            print(f"[geo] режим горизонта выбран автоматически: {mode}")

        step_deg = float(settings.get("horizon_step_deg") or 2.0)
        with make_bar(len(points), "горизонт", show_progress) as bar:
            for point_key, positions in frame.groupby("point_key", sort=False).indices.items():
                positions = np.asarray(positions)
                sub = frame.loc[positions]
                altitudes = sub["moon_altitude"].to_numpy(dtype=float)
                azimuths = sub["moon_azimuth"].to_numpy(dtype=float)

                if not np.isfinite(altitudes).any() or (altitudes <= -2.0).all():
                    bar.update(1)
                    continue   # Луна глубоко под горизонтом - рельеф не нужен

                if mode == "profile":
                    profile = horizon_profile(
                        topo,
                        coords[point_key]["lat"],
                        coords[point_key]["lon"],
                        elevation[point_key],
                        step_deg,
                        float(cfg["topo_max_dist_km"]),
                        float(cfg["topo_step_km"]),
                    )
                    safe_az = np.nan_to_num(azimuths, nan=0.0, posinf=0.0, neginf=0.0)
                    index = np.rint(np.mod(safe_az, 360.0) / step_deg).astype(int) % profile.size
                    angles = np.where(np.isfinite(azimuths), profile[index], 0.0)
                else:
                    angles = np.asarray(
                        topo.moon_horizon_angles(
                            coords[point_key]["lat"],
                            coords[point_key]["lon"],
                            elevation[point_key],
                            altitudes,
                            azimuths,
                        ),
                        dtype=float,
                    )

                angles = np.where(np.isfinite(angles), angles, 0.0)
                angles = np.where(altitudes > -2.0, angles, 0.0)
                horizon[positions] = angles
                bar.update(1)

    frame = apply_moon_horizon(frame, horizon)

    # ------------------------------------------------- NTL / снег / F10.7
    today = date.today()
    frame["data_date"] = [min(d, today) for d in frame["ldt_date"]]
    geo_keys = sorted(
        {(p, d) for p, d in zip(frame["point_key"], frame["data_date"])},
        key=lambda item: (item[0], item[1]),
    )
    print(f"[geo-data] комбинаций (точка x дата): {len(geo_keys)} "
          f"(NTL + снег, при отсутствии гранул — дозагрузка)")

    ntl = NTLProvider(cfg, logger)
    snow = SnowProvider(cfg, logger)
    f107 = F107Provider(cfg, logger)
    required_features = set(feature_names)

    ntl_cache: Dict[Tuple[str, date], Dict[str, float]] = {}
    snow_cache: Dict[Tuple[str, date], float] = {}

    with make_bar(len(geo_keys), "NTL/снег", show_progress) as bar:
        for point_key, data_date in geo_keys:
            lat = coords[point_key]["lat"]
            lon = coords[point_key]["lon"]
            bar.set_postfix_str(f"{point_key} {data_date}")

            ntl_cache[(point_key, data_date)] = ntl.aggregate(
                lat, lon, data_date, required=required_features
            )
            snow_cache[(point_key, data_date)] = snow.snow_fraction(lat, lon, data_date)
            bar.update(1)

    for key, values in ntl_cache.items():
        mask = (frame["point_key"] == key[0]) & (frame["data_date"] == key[1])
        for name, value in values.items():
            frame.loc[mask, name] = value

    snow_values = np.array(
        [snow_cache.get((p, d), np.nan) for p, d in zip(frame["point_key"], frame["data_date"])],
        dtype=float,
    )
    # [ПРЕДПОЛОЖЕНИЕ] has_snow_filled = 1, если снег подставлен (было NaN)
    snow_missing = ~np.isfinite(snow_values)
    frame["has_snow_filled"] = snow_missing.astype(int)
    frame["snow_fraction"] = np.where(snow_missing, 0.0, snow_values)

    f107_cache = {d: f107.value_for(d) for d in frame["ldt_date"].unique()}
    frame["obs_F10_7lag4d"] = frame["ldt_date"].map(f107_cache)

    aod_mean = float(meta["scaler_X_mean"][feature_names.index("aerosol_optical_depth")])
    frame["aerosol_optical_depth"] = frame["aerosol_optical_depth"].fillna(aod_mean)

    # ------------------------------------------------------ признаки -> модель
    print("[model] сборка признаков и предсказание")
    prepared, x_scaled = build_model_input(
        frame, meta, cfg, logger, lags_precomputed=True
    )
    predictions, spread = ensemble.predict(x_scaled, groups_index, y_mean, y_scale)

    prepared = prepared.set_index("row_id")

    # --- диагностика: какие признаки пришли пустыми (до подстановки среднего)
    nan_counts: Dict[str, int] = {}
    for name in feature_names:
        if name in prepared.columns:
            count = int(pd.to_numeric(prepared[name], errors="coerce").isna().sum())
            if count:
                nan_counts[name] = count
    if nan_counts:
        detail = ", ".join(
            f"{name}={count}" for name, count in sorted(nan_counts.items(), key=lambda kv: -kv[1])
        )
        print(f"[nan] признаки с пустыми значениями (заменены средним по обучению): {detail}")
        print("[nan] в выходном CSV эти ячейки оставлены пустыми — можно отфильтровать")
    else:
        print("[nan] все признаки собраны полностью")

    # --------------------------------------------------------------- вывод
    result = raw.copy()
    result["SQM_pred"] = pd.Series(predictions, index=prepared.index).reindex(
        np.arange(len(raw))
    ).to_numpy()
    result["sqm_std"] = pd.Series(spread, index=prepared.index).reindex(
        np.arange(len(raw))
    ).to_numpy()

    added = 0
    for name in feature_names:
        if name in result.columns:
            continue          # например lat/lon уже есть во входе
        if name not in prepared.columns:
            print(f"[warn] признак '{name}' не собран — колонка не добавлена")
            continue
        result[name] = prepared[name].reindex(np.arange(len(raw))).to_numpy()
        added += 1

    # невалидные строки не должны попасть в предсказание
    valid_full = np.zeros(len(raw), dtype=bool)
    valid_full[np.asarray(frame["row_id"], dtype=int)] = True
    result.loc[~valid_full, "SQM_pred"] = np.nan
    result.loc[~valid_full, "sqm_std"] = np.nan

    output_path = Path(settings["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\n[out] {output_path}")
    print(f"[out] строк: {len(result)}, добавлено признаков: {added}, "
          f"моделей в ансамбле: {ensemble.size}")

    # ------------------------------------------------------------- метрики
    if mapping.get("sqm"):
        truth = pd.to_numeric(result[mapping["sqm"]], errors="coerce").to_numpy(dtype=float)
        pred = result["SQM_pred"].to_numpy(dtype=float)
        mask = np.isfinite(truth) & np.isfinite(pred)
        if mask.any():
            error = pred[mask] - truth[mask]
            metrics = {
                "n": int(mask.sum()),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
                "bias": float(np.mean(error)),
                "n_models": ensemble.size,
            }
            print("\n" + "=" * 58)
            print(f"MAE  : {metrics['mae']:.4f} mag/arcsec^2")
            print(f"RMSE : {metrics['rmse']:.4f}")
            print(f"Bias : {metrics['bias']:+.4f}")
            print(f"Точек: {metrics['n']} (ансамбль из {metrics['n_models']} моделей)")
            print("=" * 58)
            if settings.get("summary_json"):
                Path(settings["summary_json"]).write_text(
                    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(f"[out] метрики: {settings['summary_json']}")
        else:
            print("[warn] в колонке SQM нет валидных значений — метрики не посчитаны")

    return 0


# ===========================================================================
# CLI: все аргументы НЕобязательные и лишь перекрывают batch_config.py
# ===========================================================================
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Пакетный инференс SQM. Без аргументов берёт всё из scripts/batch_config.py"
    )
    # default=argparse.SUPPRESS -> в namespace попадают ТОЛЬКО явно заданные аргументы
    parser.add_argument("--input", default=argparse.SUPPRESS, help="входной CSV")
    parser.add_argument("--output", default=argparse.SUPPRESS, help="выходной CSV")
    parser.add_argument("--config", default=argparse.SUPPRESS, help="JSON-конфиг поверх batch_config.py")

    parser.add_argument("--lat-col", default=argparse.SUPPRESS)
    parser.add_argument("--lon-col", default=argparse.SUPPRESS)
    parser.add_argument("--utc-col", default=argparse.SUPPRESS)
    parser.add_argument("--ldt-col", default=argparse.SUPPRESS)
    parser.add_argument("--sqm-col", default=argparse.SUPPRESS)

    parser.add_argument("--model-dir", default=argparse.SUPPRESS)
    parser.add_argument("--max-models", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--meta", default=argparse.SUPPRESS)
    parser.add_argument("--device", default=argparse.SUPPRESS)

    parser.add_argument("--horizon-mode", default=argparse.SUPPRESS,
                        choices=["auto", "exact", "profile", "off"])
    parser.add_argument("--horizon-profile-threshold", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--horizon-step-deg", type=float, default=argparse.SUPPRESS)

    parser.add_argument("--max-downloads", type=int, default=argparse.SUPPRESS,
                        help="лимит дозагрузки гранул (0 = без лимита)")
    parser.add_argument("--no-download", action="store_true", default=argparse.SUPPRESS,
                        help="не скачивать отсутствующие гранулы")

    parser.add_argument("--limit", type=int, default=argparse.SUPPRESS,
                        help="обработать только первые N строк")
    parser.add_argument("--summary-json", default=argparse.SUPPRESS)
    parser.add_argument("--no-progress", action="store_true", default=argparse.SUPPRESS)
    parser.add_argument("--quiet", action="store_true", default=argparse.SUPPRESS)

    parser.add_argument("--print-config", action="store_true", default=argparse.SUPPRESS,
                        help="показать итоговые настройки и выйти")
    return parser


def resolve_settings(cli_overrides: Dict) -> Dict:
    """BATCH_CONFIG -> JSON (--config) -> явные CLI-аргументы."""
    settings = dict(BATCH_CONFIG)

    config_path = cli_overrides.pop("config", None)
    if config_path:
        path = Path(config_path)
        if not path.exists():
            raise SystemExit(f"нет файла конфигурации: {path}")
        settings.update(json.loads(path.read_text(encoding="utf-8")))
        print(f"[cfg] JSON-конфиг: {path}")

    settings.update(cli_overrides)
    return settings


def _make_console_safe() -> None:
    """Консоль Windows (cp1251) не умеет часть символов -> не падаем, а заменяем их."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _make_console_safe()
    args = build_parser().parse_args(argv)
    settings = resolve_settings(vars(args))

    if settings.get("print_config"):
        print(json.dumps(settings, ensure_ascii=False, indent=2, default=str))
        return 0

    print("=" * 70)
    print("Пакетный инференс SQM — настройки из scripts/batch_config.py")
    print("=" * 70)
    return run(settings)


if __name__ == "__main__":
    raise SystemExit(main())
