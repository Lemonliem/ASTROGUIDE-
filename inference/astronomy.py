"""
Астрономические признаки (astropy).

[ОЧИЩЕНО] Из backFull.py/ParametrFrom_astropy.py убраны print-и и промежуточные
DataFrame-копии; функция работает с произвольным числом моментов времени и
возвращает DataFrame ровно с теми колонками, что нужны модели.
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd

from astropy.coordinates import AltAz, EarthLocation, Galactic, get_body, get_sun
from astropy.time import Time
from astropy.units import deg, m
from astropy.utils import iers
from astropy.utils.exceptions import AstropyWarning

# Отключаем скачивание IERS из сети (как в обучении)
iers.conf.auto_download = False
iers.conf.iers_degraded_accuracy = "ignore"
warnings.simplefilter("ignore", category=AstropyWarning)


ASTRO_COLUMNS = [
    "sun_altitude",
    "moon_altitude",
    "moon_azimuth",
    "moon_illumination",
    "moon_airmass",
    "galactic_latitude_zenith",
]


def compute_astronomy(
    times_utc: Sequence[pd.Timestamp],
    lat: float,
    lon: float,
    elevation: float,
) -> pd.DataFrame:
    """
    Считает астрономические признаки для набора моментов времени (UTC).

    Возвращает DataFrame с колонками ASTRO_COLUMNS (индекс 0..N-1).
    """
    times_index = pd.DatetimeIndex(pd.to_datetime(list(times_utc), utc=True))
    times = Time(times_index.to_numpy(), scale="utc")

    locations = EarthLocation(
        lat=float(lat) * deg,
        lon=float(lon) * deg,
        height=float(elevation) * m,
    )
    altaz_frame = AltAz(obstime=times, location=locations)

    sun = get_sun(times)
    moon = get_body("moon", times, location=locations)

    sun_altaz = sun.transform_to(altaz_frame)
    moon_altaz = moon.transform_to(altaz_frame)

    out = pd.DataFrame(index=np.arange(len(times_index)))
    out["sun_altitude"] = np.atleast_1d(sun_altaz.alt.deg).astype(float)
    out["moon_altitude"] = np.atleast_1d(moon_altaz.alt.deg).astype(float)
    out["moon_azimuth"] = np.atleast_1d(moon_altaz.az.deg).astype(float)

    # Фаза Луны через элонгацию
    elongation = np.atleast_1d(sun.separation(moon).rad).astype(float)
    out["moon_illumination"] = (1.0 + np.cos(np.pi - elongation)) / 2.0

    # Воздушная масса (Kasten & Young)
    alt = np.clip(out["moon_altitude"].to_numpy(), 0.1, 90.0)
    airmass = 1.0 / (np.sin(np.radians(alt)) + 0.50572 * (alt + 6.07995) ** -1.6364)
    out["moon_airmass"] = np.where(out["moon_altitude"].to_numpy() > 0, airmass, 0.0)

    # Галактическая широта зенита
    zenith = AltAz(alt=90 * deg, az=0 * deg, obstime=times, location=locations)
    out["galactic_latitude_zenith"] = np.atleast_1d(zenith.transform_to(Galactic()).b.deg).astype(float)

    return out[ASTRO_COLUMNS]


def apply_moon_horizon(df: pd.DataFrame, horizon_angles: Sequence[float]) -> pd.DataFrame:
    """
    Добавляет moon_horizon_angle / moon_clearance и гасит лунный свет,
    если Луна за препятствием (как в backFull.py).
    """
    df = df.copy()
    df["moon_horizon_angle"] = np.asarray(horizon_angles, dtype=float)
    df["moon_clearance"] = df["moon_altitude"] - df["moon_horizon_angle"]

    blocked = df["moon_clearance"] <= 0
    df.loc[blocked, "moon_airmass"] = 0.0
    df.loc[blocked, "moon_illumination"] = 0.0

    df["moon_az_sin"] = np.sin(np.radians(df["moon_azimuth"]))
    df["moon_az_cos"] = np.cos(np.radians(df["moon_azimuth"]))
    return df
