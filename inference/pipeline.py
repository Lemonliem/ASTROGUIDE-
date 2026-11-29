"""
Оркестратор инференса.

Сценарий (как в ТЗ):
    пользователь вводит (lat, lon, дата/время) ->
      [параллельно] погода Open-Meteo + AOD
      астрономия (astropy) + угол закрытия горизонта (OpenTopoData/DEM)
      NTL (VNP46A2) + снег (MOD10A1F) + F10.7
      -> признаки -> StandardScaler -> 5 прогонов модели -> 5 значений SQM.

Прогнозируемые часы независимы: сеть получает одну строку-час и отдаёт одно значение.
(Внутри predict_sqm все 5 строк идут одним батчем - это математически эквивалентно
5 отдельным прогонам, т.к. BatchNorm в eval-режиме использует running-статистику.)
"""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .astronomy import apply_moon_horizon, compute_astronomy
from .config import CONFIG, WEATHER_VARS
from .ensemble import EnsemblePredictor, load_ensemble
from .features import build_model_input
from .f107 import F107Provider
from .geo import TopoProvider
from .model import build_groups_index
from .ntl import NTLProvider
from .snow import SnowProvider
from .weather import build_daily_aggregates, fetch_hourly_weather

DAILY_COLUMNS = [
    "daily_cloud_cover_mean",
    "daily_cloud_cover_low_mean",
    "daily_cloud_cover_mid_mean",
    "daily_temp_max",
    "daily_snowfall_mean",
    "daily_aod_mean",
]


def _to_utc(naive_local: pd.Timestamp, tz_name: str) -> pd.Timestamp:
    """Локальное naive-время -> UTC. Устойчиво к переходам на летнее время."""
    try:
        localized = naive_local.tz_localize(tz_name, ambiguous=True, nonexistent="shift_forward")
    except Exception:  # noqa: BLE001
        localized = naive_local.tz_localize("UTC")
    return localized.tz_convert("UTC")


def _resolve_timezone(lat: float, lon: float) -> str:
    try:
        from timezonefinder import TimezoneFinder

        return TimezoneFinder().timezone_at(lat=lat, lng=lon) or "UTC"
    except Exception:  # noqa: BLE001
        return "UTC"


class SQMPredictor:
    """Точка входа для продакшена: создаётся один раз, вызывается многократно."""

    def __init__(self, cfg: Optional[dict] = None, logger: Callable[[str], None] = print):
        self.cfg = cfg or CONFIG
        self.log = logger

        meta_path = Path(self.cfg["meta_json"])
        if not meta_path.exists():
            raise FileNotFoundError(f"не найден meta.json: {meta_path}")
        self.meta: Dict = json.loads(meta_path.read_text(encoding="utf-8"))

        # [ИЗМЕНЕНО] вместо одной модели - ансамбль всех *.pth из mod/
        self.ensemble: EnsemblePredictor = load_ensemble(self.cfg, self.log)
        self.groups_index = build_groups_index(self.meta["X_features"], self.log)
        self._validate_groups()
        self.y_mean = float(self.meta["scaler_y_mean"])
        self.y_scale = float(self.meta["scaler_y_scale"])

        self.topo = TopoProvider(self.cfg, self.log)
        self.ntl = NTLProvider(self.cfg, self.log)
        self.snow = SnowProvider(self.cfg, self.log)
        self.f107 = F107Provider(self.cfg, self.log)

    def _validate_groups(self) -> None:
        """Страховка: набор признаков из meta.json должен совпасть с входом модели."""
        reference = self.ensemble.models[0]
        expected = {
            "astro": reference.astro_branch[0].in_features,
            "weather": reference.weather_branch[0].in_features,
            "geo_ntl": reference.geo_branch[0].in_features,
            "time": reference.time_branch[0].in_features,
        }
        for group, dim in expected.items():
            got = len(self.groups_index[group])
            if got != dim:
                raise RuntimeError(
                    f"ветка '{group}': модель ждёт {dim} признаков, а по meta.json собрано {got}. "
                    f"Проверь, что meta.json соответствует чекпоинту."
                )
        self.log(f"[model] ветки: {expected} | моделей в ансамбле: {self.ensemble.size}")

    def model_metrics(self) -> Dict:
        """Сводка по ансамблю для UI: количество моделей и MAE."""
        return self.ensemble.metrics()

    # ------------------------------------------------------------------ API
    def predict(
        self,
        lat: float,
        lon: float,
        request_date: Union[str, date, datetime, pd.Timestamp, None] = None,
        prediction_hours: Optional[Sequence[int]] = None,
    ) -> pd.DataFrame:
        """
        Возвращает DataFrame:
            hour_local | ldt | utc | sqm_pred | sqm_std | cloud_cover_low |
            sun_altitude | moon_altitude | moon_illumination
        """
        lat = float(lat)
        lon = float(lon)
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            raise ValueError(f"некорректные координаты: lat={lat}, lon={lon}")

        base_date = self._resolve_base_date(request_date)
        hours = list(prediction_hours) if prediction_hours is not None else list(self.cfg["prediction_hours"])
        tz_name = _resolve_timezone(lat, lon)
        self.log(f"[pipeline] {lat:.5f}, {lon:.5f} | дата {base_date} | TZ {tz_name} | часы {hours}")

        # ---------------------------------------------------------- 1. времена
        night_hours = sorted(set(hours) | set(self.cfg["daily_agg_hours"]))
        rows: List[Dict] = []
        for hour in night_hours:
            local_ts = pd.Timestamp(base_date) + pd.Timedelta(hours=hour)
            rows.append({
                "LDT": local_ts,
                "UTC": _to_utc(local_ts, tz_name),
                "is_prediction": hour in hours,
                "is_night": True,
            })

        if str(self.cfg["lag_midnight_mode"]).lower() == "real":
            helper_local = pd.Timestamp(base_date) - pd.Timedelta(hours=1)
            rows.append({
                "LDT": helper_local,
                "UTC": _to_utc(helper_local, tz_name),
                "is_prediction": False,
                "is_night": False,
            })

        frame = pd.DataFrame(rows)
        frame["station_id"] = f"{lat:.4f}_{lon:.4f}"

        # ------------------------------------------------------ 2. рельеф/высоты
        elevation = self.topo.elevation(lat, lon)
        frame["lat"] = lat
        frame["lon"] = lon
        frame["elevation"] = elevation
        self.log(f"[pipeline] высота точки: {elevation:.1f} м")

        # ------------------------------------------------------------- 3. погода
        utc_dates = sorted({ts.date() for ts in frame["UTC"]})
        weather = fetch_hourly_weather(
            lat, lon, utc_dates[0], utc_dates[-1], self.cfg, self.log
        )
        if weather.empty:
            raise RuntimeError("не удалось получить прогноз погоды (Open-Meteo)")

        for column in WEATHER_VARS + ["aerosol_optical_depth"]:
            if column not in weather.columns:
                weather[column] = np.nan

        frame["UTC_hour"] = frame["UTC"].dt.floor("h")
        frame = frame.merge(
            weather, left_on="UTC_hour", right_on="time", how="left"
        ).drop(columns=["time"])

        frame["precipitation"] = pd.to_numeric(frame["precipitation"], errors="coerce").fillna(0.0)
        frame["snowfall"] = pd.to_numeric(frame["snowfall"], errors="coerce").fillna(0.0)

        # ------------------------------------------- 4. суточные агрегаты погоды
        frame = self._attach_daily_aggregates(frame)

        # --------------------------------------------------------- 5. астрономия
        astro = compute_astronomy(frame["UTC"].tolist(), lat, lon, elevation)
        for column in astro.columns:
            frame[column] = astro[column].to_numpy()

        horizon = self.topo.moon_horizon_angles(
            lat, lon, elevation,
            frame["moon_altitude"].to_numpy(dtype=float),
            frame["moon_azimuth"].to_numpy(dtype=float),
        )
        frame = apply_moon_horizon(frame, horizon)

        # ------------------------------------------------- 6. NTL / снег / F10.7
        data_date = min(base_date, date.today())
        if data_date != base_date:
            self.log(f"[pipeline] дата запроса в будущем - NTL/снег берём на {data_date}")

        # required=meta['X_features']: всё, чего нет в meta.json, не считается и не читается
        ntl_features = self.ntl.aggregate(
            lat, lon, data_date, required=set(self.meta["X_features"])
        )
        for name, value in ntl_features.items():
            frame[name] = value

        snow_value = self.snow.snow_fraction(lat, lon, data_date)
        # [ПРЕДПОЛОЖЕНИЕ] has_snow_filled = 1, если снег пришлось подставить (было NaN)
        snow_missing = bool(np.isnan(snow_value))
        frame["has_snow_filled"] = int(snow_missing)
        frame["snow_fraction"] = 0.0 if snow_missing else float(snow_value)

        frame["obs_F10_7lag4d"] = self.f107.value_for(base_date)
        frame["aerosol_optical_depth"] = pd.to_numeric(
            frame["aerosol_optical_depth"], errors="coerce"
        ).fillna(float(self.meta["scaler_X_mean"][self.meta["X_features"].index("aerosol_optical_depth")]))
        frame.to_csv(r'F:\SQM\testRES.csv',index=False)

        # ---------------------------------------------------- 7. признаки -> модель
        prepared, x_scaled = build_model_input(frame, self.meta, self.cfg, self.log)
        # [ИЗМЕНЕНО] усреднение по ансамблю; std - разброс между моделями
        predictions, spread = self.ensemble.predict(
            x_scaled, self.groups_index, self.y_mean, self.y_scale
        )

        # [ДОБАВЛЕНО] процент нижней облачности на час прогноза (сырое поле Open-Meteo).
        # Используется сайтом вместо "разброса между моделями".
        if "cloud_cover_low" in prepared.columns:
            low_cloud = pd.to_numeric(prepared["cloud_cover_low"], errors="coerce").to_numpy(dtype=float)
        else:
            low_cloud = np.full(len(prepared), np.nan, dtype=float)

        result = pd.DataFrame({
            "hour_local": prepared["LDT"].dt.hour.to_numpy(),
            "ldt": prepared["LDT"].to_numpy(),
            "utc": prepared["UTC"].to_numpy(),
            "sqm_pred": np.round(predictions, 3),
            "sqm_std": np.round(spread, 3),
            "cloud_cover_low": np.round(low_cloud, 0),
            "sun_altitude": np.round(prepared["sun_altitude"].to_numpy(dtype=float), 2),
            "moon_altitude": np.round(prepared["moon_altitude"].to_numpy(dtype=float), 2),
            "moon_illumination": np.round(prepared["moon_illumination"].to_numpy(dtype=float), 3),
        })
        result = result.sort_values("ldt").reset_index(drop=True)

        self.log(f"[pipeline] готово: {len(result)} предсказаний")
        return result

    # -------------------------------------------------------------- вспомогательное
    @staticmethod
    def _resolve_base_date(value) -> date:
        if value is None:
            return date.today()
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, pd.Timestamp):
            return value.date()
        if isinstance(value, date):
            return value
        parsed = pd.to_datetime(str(value), format="ISO8601", errors="coerce")
        if pd.isna(parsed):
            raise ValueError(f"не удалось разобрать дату: {value!r}")
        return parsed.date()

    def _attach_daily_aggregates(self, frame: pd.DataFrame) -> pd.DataFrame:
        night = frame[frame["is_night"]].copy()
        night["local_date"] = night["LDT"].dt.date
        # build_daily_aggregates ожидает колонку 'time' (UTC); после merge она уже удалена
        night["time"] = night["UTC"]

        daily = build_daily_aggregates(night, self.cfg["daily_agg_mode"])
        if daily.empty:
            self.log("[pipeline] суточные агрегаты не посчитаны - подставляю NaN")
            for column in DAILY_COLUMNS:
                frame[column] = np.nan
            return frame

        if self.cfg["daily_agg_mode"] == "local_night":
            frame["_key"] = frame["LDT"].dt.date
        else:
            frame["_key"] = frame["UTC"].dt.date

        frame = frame.merge(daily, left_on="_key", right_on="date", how="left")
        return frame.drop(columns=["_key", "date"])

    # ------------------------------------------------------------------ batch
    def predict_from_csv(self, csv_path, **kwargs) -> pd.DataFrame:
        """CSV с колонками LDT,lat,lon (как test_request.csv)."""
        requests = pd.read_csv(csv_path)
        required = {"LDT", "lat", "lon"}
        if not required.issubset(requests.columns):
            raise ValueError(f"в {csv_path} нужны колонки {sorted(required)}")

        results = []
        for _, row in requests.iterrows():
            table = self.predict(row["lat"], row["lon"], request_date=row["LDT"], **kwargs)
            table["lat"] = float(row["lat"])
            table["lon"] = float(row["lon"])
            results.append(table)

        #df=pd.concat(results, ignore_index=True) if results else pd.DataFrame()
        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()
