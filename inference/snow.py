"""
Снег: доля снежного покрова из MOD10A1F (HDF4, pyhdf).

Алгоритм 1:1 как в snow_pars_MODIS.py / backFull.py:
  * тайл hXXvYY и пиксель (row, col) через синусоидальную проекцию MODIS;
  * медиана валидных значений за t-1, t-2, t-3 (значения > 100 - NoData);
  * деление на 100 -> доля 0..1.

[ИЗМЕНЕНО]
  * SDS пробуется по списку: CGF_NDSI_Snow_Cover -> NDSI_Snow_Cover
    (в backFull.py использовался CGF-вариант, в snow_pars_MODIS.py - обычный);
  * если файла нет на диске - попытка дозагрузки через earthaccess (если установлен).
"""
from __future__ import annotations

import glob
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from .config import CONFIG


#


class SnowProvider:
    def __init__(self, cfg: Optional[dict] = None, logger: Callable[[str], None] = print):
        self.cfg = cfg or CONFIG
        self.scfg = self.cfg["snow"]
        self.log = logger
        self.base_dir = Path(self.cfg["mod10a1f_dir"])
        self._proj = None
        self._sds_name: Optional[str] = None   # определяется автоматически по первому файлу

    # ------------------------------------------------------------ проекция
    def _projection(self):
        if self._proj is None:
            from pyproj import Proj

            self._proj = Proj(
                "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 "
                "+a=6371007.181 +b=6371007.181 +units=m +no_defs"
            )
        return self._proj

    def tile_and_pixel(self, lat: float, lon: float):
        tile_size = 1111950.519667
        x_min_global = -20015109.354
        y_max_global = 10007554.677

        x, y = self._projection()(lon, lat)
        h = int((x - x_min_global) // tile_size)
        v = int((y_max_global - y) // tile_size)
        tile_name = f"h{h:02d}v{v:02d}"

        tile_x_min = x_min_global + h * tile_size
        tile_y_max = y_max_global - v * tile_size
        col = int((x - tile_x_min) // 500)
        row = int((tile_y_max - y) // 500)
        return tile_name, row, col

    # -------------------------------------------------------------- чтение
    def _find_file(self, day: date, tile_name: str) -> Optional[str]:
        pattern = os.path.join(str(self.base_dir), f"MOD10A1F.A{day:%Y%j}.{tile_name}.*.hdf")
        matches = glob.glob(pattern)
        return matches[0] if matches else None

    def _resolve_sds_name(self, handle) -> str:
        """
        [ИЗМЕНЕНО] Слой ищется автоматически, а не берётся жёстко:
          1) кандидаты из конфига (CGF_NDSI_Snow_Cover -> NDSI_Snow_Cover);
          2) любой слой, где есть 'cgf' и 'ndsi';
          3) любой слой, где есть 'ndsi' и 'snow';
          4) любой слой с 'ndsi' / с 'snow'.
        Имя кэшируется - у всех гранул MOD10A1F структура одинаковая.
        """
        if self._sds_name is not None:
            return self._sds_name

        try:
            available = list(handle.datasets().keys())
        except Exception:  # noqa: BLE001
            available = []

        for name in self.scfg["sds_candidates"]:
            if name in available:
                self._sds_name = name
                self.log(f"[snow] слой данных: {name}")
                return name

        lowered = {name.lower(): name for name in available}

        def _pick(predicate) -> Optional[str]:
            for low, original in lowered.items():
                if predicate(low):
                    return original
            return None

        chosen = (
            _pick(lambda s: "cgf" in s and "ndsi" in s)
            or _pick(lambda s: "ndsi" in s and "snow" in s)
            or _pick(lambda s: "ndsi" in s)
            or _pick(lambda s: "snow" in s)
        )
        if chosen is None:
            raise KeyError(f"слой снега не найден, доступно: {available}")

        self._sds_name = chosen
        self.log(f"[snow] слой найден автоматически: {chosen}")
        return chosen

    def _read_pixel(self, filepath: str, row: int, col: int) -> float:
        try:
            from pyhdf.SD import SD, SDC

            handle = SD(filepath, SDC.READ)
            try:
                name = self._resolve_sds_name(handle)
                dataset = handle.select(name)
                value = dataset[row, col]
                dataset.endaccess()
            finally:
                handle.end()
        except Exception as exc:  # noqa: BLE001
            self.log(f"[snow] ошибка чтения {os.path.basename(filepath)}: {exc}")
            return float("nan")

        if value is None:
            return float("nan")
        value = float(value)
        # 255 / >100 - NoData (облака, отсутствие наблюдений)
        if value > 100:
            return float("nan")
        return value

    # ---------------------------------------------------------- дозагрузка
    def _download_days(self, days: List[date], tile_name: str) -> None:
        if not self.scfg["auto_download"] or not days:
            return
        try:
            import earthaccess
            earthaccess.login(strategy="netrc")
        except ImportError:
            self.log("[snow] earthaccess не установлен - автодозагрузка недоступна")
            return

        try:
            logged = False
            for strategy in ("netrc", "environment"):
                try:
                    earthaccess.login(strategy=strategy)
                    logged = True
                    break
                except Exception:  # noqa: BLE001
                    continue
            if not logged:
                self.log("[snow] не удалось авторизоваться в Earthdata - автодозагрузка пропущена")
                return

            start = min(days).isoformat()
            end = max(days).isoformat()
            granules = earthaccess.search_data(
                concept_id=self.scfg["concept_id"], temporal=(start, end), count=-1
            )
            filtered = [g for g in granules if tile_name in str(g.get("meta", {}).get("native-id", ""))]
            if filtered:
                self.base_dir.mkdir(parents=True, exist_ok=True)
                earthaccess.download(filtered, str(self.base_dir))
                self.log(f"[snow] докачано {len(filtered)} гранул MOD10A1F ({tile_name})")
            else:
                self.log(f"[snow] в архиве нет MOD10A1F {tile_name} за {start}..{end}")
        except Exception as exc:  # noqa: BLE001
            self.log(f"[snow] автодозагрузка не удалась: {exc}")

    # -------------------------------------------------------------- публичное
    def snow_fraction(self, lat: float, lon: float, target_date: date) -> float:
        tile_name, row, col = self.tile_and_pixel(lat, lon)
        days = [target_date - timedelta(days=back) for back in self.scfg["days_back"]]

        missing = [day for day in days if self._find_file(day, tile_name) is None]
        if missing:
            self._download_days(missing, tile_name)

        values: List[float] = []
        for day in days:
            filepath = self._find_file(day, tile_name)
            if filepath is None:
                continue
            value = self._read_pixel(filepath, row, col)
            if not np.isnan(value):
                values.append(value)

        if not values:
            self.log(f"[snow] нет валидных значений MOD10A1F для {lat:.4f},{lon:.4f} -> NaN")
            return float("nan")

        return float(np.median(values)) / 100.0
