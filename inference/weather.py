"""
Погода: Open-Meteo (forecast) + Open-Meteo Air Quality (AOD).

[ОПТИМИЗИРОВАНО] В backFull.py запросы шли последовательно с sleep 10 с между
повторами. Здесь:
  * погода и AOD запрашиваются одновременно (ThreadPoolExecutor(2));
  * есть цепочка fallback-эндпоинтов (forecast -> historical-forecast -> archive),
    чтобы работать и на прошедшие даты;
  * повторы с экспоненциальной паузой и корректной обработкой 429.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Callable, Optional, Tuple

import pandas as pd

from .config import AIR_VARS, CONFIG, WEATHER_VARS
from .net import make_session, request_json


def _as_frame(payload: Optional[dict]) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    hourly = payload.get("hourly") or {}
    if not hourly:
        return pd.DataFrame()
    frame = pd.DataFrame(hourly)
    if "time" not in frame.columns:
        return pd.DataFrame()
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    return frame.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)


def fetch_hourly_weather(
    lat: float,
    lon: float,
    start_date: date,
    end_date: date,
    cfg: Optional[dict] = None,
    logger: Callable[[str], None] = print,
) -> pd.DataFrame:
    """
    Почасовая погода + AOD за диапазон UTC-дат.

    Возвращает DataFrame с колонками: time (UTC) + WEATHER_VARS + AIR_VARS.
    Пустой DataFrame, если ничего получить не удалось.
    """
    cfg = cfg or CONFIG
    session = make_session()
    common = {
        "latitude": round(float(lat), 4),
        "longitude": round(float(lon), 4),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "timezone": "UTC",
    }

    def _weather() -> pd.DataFrame:
        params = {**common, "hourly": ",".join(WEATHER_VARS)}
        for url in [cfg["weather_url"], *cfg["weather_url_fallbacks"]]:
            payload = request_json(
                session, url, params,
                attempts=cfg["http_attempts"], timeout=cfg["weather_timeout"], logger=logger,
            )
            frame = _as_frame(payload)
            if not frame.empty:
                if url != cfg["weather_url"]:
                    logger(f"[weather] использован резервный эндпоинт: {url.split('/')[2]}")
                return frame
        return pd.DataFrame()

    def _air() -> pd.DataFrame:
        params = {**common, "hourly": ",".join(AIR_VARS)}
        payload = request_json(
            session, cfg["air_url"], params,
            attempts=cfg["http_attempts"], timeout=cfg["weather_timeout"], logger=logger,
        )
        frame = _as_frame(payload)
        return frame[["time", *AIR_VARS]] if not frame.empty and AIR_VARS[0] in frame.columns else pd.DataFrame()

    # [ОПТИМИЗАЦИЯ] два независимых запроса - параллельно
    with ThreadPoolExecutor(max_workers=2) as pool:
        future_weather = pool.submit(_weather)
        future_air = pool.submit(_air)
        weather = future_weather.result()
        air = future_air.result()

    if weather.empty:
        logger("[weather] погоду получить не удалось")
        return pd.DataFrame()

    if not air.empty:
        weather = weather.merge(air, on="time", how="left")
    elif AIR_VARS[0] not in weather.columns:
        weather[AIR_VARS[0]] = float("nan")

    return weather


def build_daily_aggregates(
    night_rows: pd.DataFrame,
    mode: str = "utc_date_rows",
) -> pd.DataFrame:
    """
    Суточные агрегаты (как в backFull.py):
        daily_cloud_cover_mean, daily_cloud_cover_low_mean, daily_cloud_cover_mid_mean,
        daily_temp_max, daily_snowfall_mean, daily_aod_mean

    night_rows должен содержать колонки: time (UTC), плюс перечисленные выше сырые поля.
    Возвращает DataFrame с индексом-датой ('date') и колонками daily_*.
    """
    frame = night_rows.copy()
    frame = frame.dropna(subset=["cloud_cover"])
    if frame.empty:
        return pd.DataFrame(columns=["date"])

    if mode == "local_night" and "local_date" in frame.columns:
        frame["date"] = frame["local_date"]
    else:
        frame["date"] = frame["time"].dt.date

    agg_spec = {
        "cloud_cover": "mean",
        "cloud_cover_low": "mean",
        "cloud_cover_mid": "mean",
        "temperature_2m": "max",
        "snowfall": "mean",
        "aerosol_optical_depth": "mean",
    }
    agg_spec = {k: v for k, v in agg_spec.items() if k in frame.columns}

    daily = frame.groupby("date").agg(agg_spec)
    # [ИСПРАВЛЕНО] имена собираем из agg_spec: "date" - это индекс, а не колонка,
    # поэтому прежний "_".join(col) склеивал БУКВЫ имени ("c_l_o_u_d_...").
    daily.columns = [f"{column}_{agg}" for column, agg in agg_spec.items()]
    daily = daily.reset_index().rename(columns={
        "cloud_cover_mean": "daily_cloud_cover_mean",
        "cloud_cover_low_mean": "daily_cloud_cover_low_mean",
        "cloud_cover_mid_mean": "daily_cloud_cover_mid_mean",
        "temperature_2m_max": "daily_temp_max",
        "snowfall_mean": "daily_snowfall_mean",
        "aerosol_optical_depth_mean": "daily_aod_mean",
    })
    return daily
