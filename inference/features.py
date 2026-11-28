"""
Сборка матрицы признаков ровно в том виде, в котором модель обучалась.

Порядок операций повторяет backFull.py -> prepare_data():
  1) взаимодействия (снег/облака/город/луна/F10.7) - на СЫРОМ NTL;
  2) циклическое кодирование времени (day_sin/cos, hour_sin/cos) по ЛОКАЛЬНОМУ времени;
  3) log1p для всех колонок 'ntl_*' содержащих 'median' или 'mean';
  4) лаги облачности на 1 час назад (с шумовым фолбэком);
  5) отбор колонок строго по meta['X_features'];
  6) нормализация (x - mean) / scale.

[ИЗМЕНЕНО] Пропуски (NaN) больше не роняют инференс: после нормализации они
превращаются в 0.0, т.е. признак принимает среднее по обучающей выборке значение.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import CONFIG


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Признаки-взаимодействия. ВАЖНО: вызывать ДО log1p по NTL."""
    df = df.copy()
    df["effective_moonlight"] = df["moon_illumination"] * np.clip(df["moon_clearance"], 0, None)
    df["snow_x_moon"] = df["snow_fraction"] * df["effective_moonlight"]
    df["snow_x_cloud"] = df["snow_fraction"] * df["cloud_cover"]
    df["snow_x_city"] = df["snow_fraction"] * df["ntl_median_10km_median_3d"]
    df["cloud_x_city"] = (df["cloud_cover"] / 100.0) * df["ntl_median_10km_median_3d"]
    df["cloud_x_city_low"] = (df["cloud_cover_low"] / 100.0) * df["ntl_median_10km_median_3d"]
    df["f107_x_darkness"] = df["obs_F10_7lag4d"] * (1 - df["moon_illumination"])
    df["moon_x_aod"] = df["moon_illumination"] * df["aerosol_optical_depth"]
    return df


def add_time_cycles(df: pd.DataFrame) -> pd.DataFrame:
    """Циклическое кодирование по локальному времени (колонка LDT)."""
    df = df.copy()
    local = pd.to_datetime(df["LDT"])
    day_of_year = local.dt.dayofyear.to_numpy(dtype=float)
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    hour = local.dt.hour.to_numpy(dtype=float) + local.dt.minute.to_numpy(dtype=float) / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df


def add_ntl_log(df: pd.DataFrame) -> pd.DataFrame:
    """log1p для NTL-агрегатов (как в prepare_data)."""
    df = df.copy()
    ntl_cols = [c for c in df.columns if "ntl_" in c and ("median" in c or "mean" in c)]
    for column in ntl_cols:
        df[column] = np.log1p(pd.to_numeric(df[column], errors="coerce").clip(lower=0))
    return df


def add_cloud_lags(
    df: pd.DataFrame,
    cfg: Optional[dict] = None,
    logger: Callable[[str], None] = print,
) -> pd.DataFrame:
    """
    Лаги облачности на 1 час назад.
    Если предыдущего часа нет - текущее значение + N(0, noise_std), clip(0, 100).
    """
    cfg = cfg or CONFIG
    df = df.copy()
    rng = np.random.default_rng(int(cfg["lag_noise_seed"]))

    for column in cfg["lag_cloud_cols"]:
        lag_name = f"{column}_lag1h"
        lagged = df.groupby("station_id")[column].shift(1)
        noise = rng.normal(0, float(cfg["lag_noise_std"]), size=len(df))
        fallback = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float) + noise
        df[lag_name] = lagged.fillna(pd.Series(fallback, index=df.index)).clip(0, 100)

        missing = int(lagged.isna().sum())
        if missing:
            logger(f"[features] {lag_name}: {missing} строк заполнено шумом (нет данных за прошлый час)")
    return df


def build_model_input(
    df: pd.DataFrame,
    meta: Dict,
    cfg: Optional[dict] = None,
    logger: Callable[[str], None] = print,
    lags_precomputed: bool = False,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    df: строки по часам (колонки LDT, station_id, is_prediction и все сырые признаки).
    Возвращает (отфильтрованный df с признаками, нормализованный X).

    lags_precomputed=True - колонки *_lag1h уже посчитаны построчно вызывающим кодом
    (используется в scripts/batch_predict.py, где время в файле произвольное и
    shift(1) по строкам неприменим).
    """
    cfg = cfg or CONFIG
    frame = df.sort_values("LDT").reset_index(drop=True)

    # 1-3: взаимодействия -> циклика -> логарифм NTL
    frame = add_interactions(frame)
    frame = add_time_cycles(frame)
    frame = add_ntl_log(frame)

    # 4: лаги облачности
    if lags_precomputed:
        for column in cfg["lag_cloud_cols"]:
            lag_name = f"{column}_lag1h"
            if lag_name in frame.columns:
                frame[lag_name] = pd.to_numeric(frame[lag_name], errors="coerce").clip(0, 100)
    else:
        # считаются по всем строкам, включая служебный час 23:00
        frame = add_cloud_lags(frame, cfg, logger)

    # 5: оставляем только прогнозируемые часы
    frame = frame[frame["is_prediction"].astype(bool)].reset_index(drop=True)

    feature_names: List[str] = list(meta["X_features"])
    mean = np.asarray(meta["scaler_X_mean"], dtype=float)
    scale = np.asarray(meta["scaler_X_scale"], dtype=float)

    if len(mean) != len(feature_names) or len(scale) != len(feature_names):
        raise RuntimeError(
            f"meta.json несогласован: признаков {len(feature_names)}, "
            f"mean {len(mean)}, scale {len(scale)}"
        )

    raw = np.full((len(frame), len(feature_names)), np.nan, dtype=float)
    missing_columns: List[str] = []
    for position, name in enumerate(feature_names):
        if name in frame.columns:
            raw[:, position] = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        else:
            missing_columns.append(name)

    if missing_columns:
        logger(f"[features] ВНИМАНИЕ: не собраны признаки {missing_columns} -> подставлено среднее")

    scaled = (raw - mean) / np.where(scale == 0, 1.0, scale)
    invalid = ~np.isfinite(scaled)
    nan_count = int(invalid.sum())
    if nan_count:
        # детализация: какие именно признаки и в скольких строках остались NaN
        per_feature = invalid.sum(axis=0)
        order = np.argsort(-per_feature)
        details = ", ".join(
            f"{feature_names[i]}={int(per_feature[i])}" for i in order if per_feature[i] > 0
        )
        rows_with_nan = int(invalid.any(axis=1).sum())
        logger(
            f"[features] {nan_count} значений были NaN -> заменены средним по обучению "
            f"(строк затронуто: {rows_with_nan} из {len(frame)}): {details}"
        )
    scaled[invalid] = 0.0

    return frame, scaled
