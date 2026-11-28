"""
Рельеф: высота точки и угол закрытия горизонта по азимуту Луны.

Источники:
  * локальный GeoTIFF (EPSG:4326), если задан CONFIG['dem_tif'];
  * иначе OpenTopoData (srtm30m), батчами по 100 точек, 1 запрос/сек.

[ОПТИМИЗИРОВАНО] В backFull.py горизонт считался отдельным HTTP-запросом на каждый час
(5 запросов + sleep 1.1 с). Здесь все точки всех часов складываются в один батч.
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .config import CONFIG
from .net import RateLimiter, make_session, request_json


class TopoProvider:
    def __init__(self, cfg: Optional[dict] = None, logger: Callable[[str], None] = print):
        self.cfg = cfg or CONFIG
        self.log = logger
        self.session = make_session()
        self.limiter = RateLimiter(self.cfg["topo_min_interval"])
        self._dem = None
        self._dem_tried = False
        self._elev_cache: dict = {}

    # ---------------------------------------------------------------- DEM
    def _dem_ds(self):
        if self._dem_tried:
            return self._dem
        self._dem_tried = True
        path = self.cfg.get("dem_tif")
        if not path:
            return None
        try:
            import rasterio

            self._dem = rasterio.open(str(path))
            self.log(f"[topo] DEM подключён: {path} (CRS={self._dem.crs})")
            if self._dem.crs is not None and str(self._dem.crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
                self.log("[topo] ВНИМАНИЕ: DEM не в EPSG:4326, высоты могут быть неверными")
        except Exception as exc:  # noqa: BLE001
            self.log(f"[topo] не удалось открыть DEM {path}: {exc}")
            self._dem = None
        return self._dem

    def _dem_elevations(self, points: Sequence[Tuple[float, float]]) -> Optional[List[Optional[float]]]:
        ds = self._dem_ds()
        if ds is None:
            return None
        values: List[Optional[float]] = []
        for lat, lon in points:
            try:
                raw = next(ds.sample([(float(lon), float(lat))]))[0]
                val = float(raw)
                values.append(None if not np.isfinite(val) or val <= -1000 else val)
            except Exception:  # noqa: BLE001
                values.append(None)
        return values

    # ---------------------------------------------------------------- API
    def _api_elevations(self, points: Sequence[Tuple[float, float]]) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        batch = int(self.cfg["topo_batch_size"])
        for start in range(0, len(points), batch):
            chunk = points[start:start + batch]
            locations = "|".join(f"{float(la):.5f},{float(lo):.5f}" for la, lo in chunk)
            data = request_json(
                self.session,
                self.cfg["opentopodata_url"],
                {"locations": locations},
                attempts=self.cfg["http_attempts"],
                timeout=30,
                limiter=self.limiter,
                logger=self.log,
            )
            results = (data or {}).get("results", []) or []
            for idx in range(len(chunk)):
                try:
                    elevation = results[idx].get("elevation")
                    out.append(None if elevation is None else float(elevation))
                except Exception:  # noqa: BLE001
                    out.append(None)
        return out

    def elevations(self, points: Sequence[Tuple[float, float]]) -> List[Optional[float]]:
        if not points:
            return []
        dem_values = self._dem_elevations(points)
        if dem_values is not None:
            return dem_values
        return self._api_elevations(points)

    def elevation(self, lat: float, lon: float) -> float:
        key = (round(float(lat), 5), round(float(lon), 5))
        if key in self._elev_cache:
            return self._elev_cache[key]
        values = self.elevations([(lat, lon)])
        elev = values[0] if values and values[0] is not None else float(self.cfg["elevation_fallback"])
        self._elev_cache[key] = elev
        return elev

    # ------------------------------------------------------------ горизонт
    def moon_horizon_angles(
        self,
        lat: float,
        lon: float,
        station_elev: float,
        moon_altitudes: Sequence[float],
        moon_azimuths: Sequence[float],
    ) -> List[float]:
        """
        Максимальный угол закрытия горизонта вдоль азимута Луны для каждого часа.
        Возвращает 0.0, если Луна глубоко под горизонтом или запрос не удался.
        """
        count = len(moon_azimuths)
        result = [0.0] * count
        max_dist = float(self.cfg["topo_max_dist_km"])
        step = float(self.cfg["topo_step_km"])
        distances = np.arange(step, max_dist + step, step)
        dist_m = distances * 1000.0

        hours_needed = [i for i in range(count) if float(moon_altitudes[i]) > -2.0]
        if not hours_needed:
            return result

        cos_lat = math.cos(math.radians(lat))
        if abs(cos_lat) < 1e-6:
            return result

        points: List[Tuple[float, float]] = []
        slices: List[Tuple[int, int, int]] = []
        for hour_idx in hours_needed:
            az_rad = math.radians(float(moon_azimuths[hour_idx]))
            dlat = (distances * math.cos(az_rad)) / 111.0
            dlon = (distances * math.sin(az_rad)) / (111.0 * cos_lat)
            begin = len(points)
            points.extend([(lat + a, lon + b) for a, b in zip(dlat, dlon)])
            slices.append((hour_idx, begin, len(points)))

        values = self.elevations(points)

        for hour_idx, begin, end in slices:
            chunk = values[begin:end]
            if not chunk or all(v is None for v in chunk):
                continue
            array = np.array([station_elev if v is None else v for v in chunk], dtype=float)
            if array.size != dist_m.size:
                continue
            delta_h = array - station_elev
            result[hour_idx] = float(np.max(np.degrees(np.arctan2(delta_h, dist_m))))

        return result
