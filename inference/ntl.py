"""
NTL: признаки светового загрязнения из VNP46A2 (VIIRS DNB, gap-filled).

Что делает модуль
-----------------
1. Находит тайлы hXXvYY в локальном архиве (<dir>/<YYYYDDD>/*.h5).
2. Для последних 15 дней со данными читает ТОЛЬКО нужные окна пикселей
   ([ИЗМЕНЕНО] в backFull.py каждый тайл читался целиком: 2400x2400 float ~ 23 МБ,
   на 15 дней x 4 тайла это ~2.7 ГБ дискового I/O; теперь - 65x65 пикселей на тайл).
3. Считает дневные метрики (3x3 / 10 км / 30 км) и берёт медианы за 3 и 15 дней.
4. Если тайла нет на диске - докачивает его из NASA LAADS (CMR + токен Earthdata).

Все константы (half-окна, sigma, флаги качества) совпадают с backFull.py.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import CONFIG
from .net import make_session, read_token

# Метрики, которые реально нужны модели (quality_flag_mode в датасет не попал)
METRICS_NEEDED = [
    "ntl_median_3x3",
    "ntl_mean_10km", "ntl_median_10km", "ntl_p90_10km",
    "ntl_dist_centroid_10km", "ntl_mean_dw10km",
    "ntl_mean_30km", "ntl_median_30km", "ntl_p90_30km",
    "ntl_dist_centroid_30km", "ntl_mean_dw30km",
    "frac_good_3x3", "frac_good_10km", "frac_good_30km",
]

_TILE_RE = re.compile(r"(h\d{2}v\d{2})")
_DATE_RE = re.compile(r"\.A(\d{4})(\d{3})\.")

# Кэш путей к SDS (общий для всех файлов - структура у гранул одинаковая)
_SDS_PATHS_CACHE: Dict[str, str] = {}


# ----------------------------------------------------------------- утилиты
def latlon_to_tile(lat: float, lon: float) -> str:
    h = max(0, min(int((lon + 180) // 10), 35))
    v = max(0, min(int((90 - lat) // 10), 17))
    return f"h{h:02d}v{v:02d}"


def tile_row_col(lat: float, lon: float, tile: str, tile_dim: int = 2400) -> Tuple[int, int]:
    h, v = int(tile[1:3]), int(tile[4:6])
    step = 10.0 / tile_dim
    col = int((lon - (-180 + h * 10)) / step)
    row = int(((90 - v * 10) - lat) / step)
    return row, col


def needed_tiles(tile: str, row: int, col: int, half: int, tile_dim: int = 2400) -> List[str]:
    ph, pv = int(tile[1:3]), int(tile[4:6])
    d_rows = {0} | ({-1} if row - half < 0 else set()) | ({1} if row + half >= tile_dim else set())
    d_cols = {0} | ({-1} if col - half < 0 else set()) | ({1} if col + half >= tile_dim else set())
    result = []
    for dv in d_rows:
        for dh in d_cols:
            nh, nv = ph + dh, pv + dv
            if 0 <= nh <= 35 and 0 <= nv <= 17:
                result.append(f"h{nh:02d}v{nv:02d}")
    return result


def _resolve_sds(handle, sds_name: str) -> str:
    if sds_name in _SDS_PATHS_CACHE:
        return _SDS_PATHS_CACHE[sds_name]
    candidates = (
        f"HDFEOS/GRIDS/VNP_Grid_DNB_BRDF_Corrected/Data Fields/{sds_name}",
        f"HDFEOS/GRIDS/VNP_Grid_DNB_2d/Data Fields/{sds_name}",
        f"HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/{sds_name}",
        sds_name,
    )
    for path in candidates:
        if path in handle:
            _SDS_PATHS_CACHE[sds_name] = path
            return path
    found: List[str] = []
    handle.visititems(
        lambda name, obj: found.append(name)
        if hasattr(obj, "shape") and name.split("/")[-1] == sds_name else None
    )
    if found:
        path = "/" + found[0]
        _SDS_PATHS_CACHE[sds_name] = path
        return path
    raise KeyError(f"SDS '{sds_name}' не найден")


def window_stats(
    ntl_win: np.ndarray,
    qual_win: np.ndarray,
    pixel_size_km: float,
    dw_sigma_km: float,
    flag_good_max: int,
    fill_cutoff: float,
) -> Dict[str, float]:
    """Статистики окна. Логика валидности/качества - как в backFull.py."""
    valid = ~np.isnan(ntl_win) & (ntl_win >= 0) & (ntl_win < fill_cutoff)
    good = valid & (qual_win <= flag_good_max)

    n_good = int(good.sum())
    n_total = int(ntl_win.size)

    if valid.any():
        values = ntl_win[valid]
        mean = float(values.mean())
        median = float(np.median(values))
        p90 = float(np.percentile(values, 90))
    else:
        mean = median = p90 = 0.0

    mean_dw = 0.0
    dist_centroid = 0.0
    if valid.any():
        height, width = ntl_win.shape
        cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
        rr, cc = np.mgrid[0:height, 0:width]
        dist = np.hypot(rr - cy, cc - cx) * pixel_size_km

        weights = np.exp(-dist / dw_sigma_km) * valid
        weight_sum = weights.sum()
        if weight_sum > 0:
            mean_dw = float((weights * np.where(valid, ntl_win, 0.0)).sum() / weight_sum)

        weighted = np.where(valid, ntl_win, 0.0)
        weighted_sum = weighted.sum()
        if weighted_sum > 0:
            dist_centroid = float(
                np.hypot(
                    (rr * weighted).sum() / weighted_sum - cy,
                    (cc * weighted).sum() / weighted_sum - cx,
                ) * pixel_size_km
            )

    return {
        "mean": mean, "median": median, "p90": p90,
        "mean_dw": mean_dw, "dist_centroid_km": dist_centroid,
        "frac_good": n_good / max(n_total, 1),
    }


class NTLProvider:
    def __init__(self, cfg: Optional[dict] = None, logger: Callable[[str], None] = print):
        self.cfg = cfg or CONFIG
        self.log = logger
        self.wcfg = self.cfg["ntl"]
        self.base_dir = Path(self.cfg["vnp46a2_dir"])

        self._dir_cache: Dict[Path, Dict[str, Path]] = {}
        self._file_cache: Dict[Tuple[date, str], Optional[Path]] = {}
        self._days_cache: Optional[List[date]] = None
        self._session = None
        self._token: Optional[str] = None

    # ------------------------------------------------------- поиск файлов
    def _candidate_dirs(self, day: date) -> List[Path]:
        return [
            self.base_dir / f"{day:%Y%j}",
            self.base_dir / f"{day:%Y-%m-%d}",
            self.base_dir,
        ]

    def _list_dir(self, folder: Path) -> Dict[str, Path]:
        if folder in self._dir_cache:
            return self._dir_cache[folder]
        mapping: Dict[str, Path] = {}
        if folder.is_dir():
            for path in folder.glob("*.h5"):
                match = _TILE_RE.search(path.name)
                if match:
                    mapping.setdefault(match.group(1), path)
        self._dir_cache[folder] = mapping
        return mapping

    def find_file(self, day: date, tile: str) -> Optional[Path]:
        key = (day, tile)
        if key in self._file_cache:
            return self._file_cache[key]
        found: Optional[Path] = None
        for folder in self._candidate_dirs(day):
            mapping = self._list_dir(folder)
            if tile in mapping:
                found = mapping[tile]
                break
        self._file_cache[key] = found
        return found

    def available_days(self) -> List[date]:
        if self._days_cache is not None:
            return self._days_cache
        days = set()
        if self.base_dir.is_dir():
            for child in self.base_dir.iterdir():
                if child.is_dir():
                    name = child.name
                    if name.isdigit() and len(name) == 7:
                        try:
                            days.add(datetime.strptime(name, "%Y%j").date())
                        except ValueError:
                            pass
                    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", name):
                        try:
                            days.add(datetime.strptime(name, "%Y-%m-%d").date())
                        except ValueError:
                            pass
            for path in self.base_dir.glob("*.h5"):
                match = _DATE_RE.search(path.name)
                if match:
                    try:
                        days.add(datetime.strptime(match.group(1) + match.group(2), "%Y%j").date())
                    except ValueError:
                        pass
        self._days_cache = sorted(days)
        if self._days_cache:
            self.log(f"[ntl] локальный архив: {len(self._days_cache)} дней "
                     f"({self._days_cache[0]} .. {self._days_cache[-1]})")
        else:
            self.log(f"[ntl] локальный архив пуст: {self.base_dir}")
        return self._days_cache

    # ------------------------------------------------------- чтение окон
    def _read_slice(self, path: Path, r0: int, r1: int, c0: int, c1: int):
        import h5py

        with h5py.File(path, "r") as handle:
            ntl_path = _resolve_sds(handle, self.wcfg["sds_ntl"])
            qual_path = _resolve_sds(handle, self.wcfg["sds_qual"])
            ntl = np.asarray(handle[ntl_path][r0:r1, c0:c1], dtype=np.float64)
            qual = np.asarray(handle[qual_path][r0:r1, c0:c1], dtype=np.int32)
        return ntl, qual

    def _build_window(
        self, day: date, primary_tile: str, row: int, col: int, half: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        tile_dim = int(self.wcfg["tile_dim"])
        size = 2 * half + 1
        ntl_win = np.full((size, size), np.nan, dtype=np.float64)
        qual_win = np.full((size, size), int(self.wcfg["qual_nodata"]), dtype=np.int32)

        ph, pv = int(primary_tile[1:3]), int(primary_tile[4:6])
        global_r0, global_c0 = row - half, col - half

        for tile in needed_tiles(primary_tile, row, col, half, tile_dim):
            path = self.find_file(day, tile)
            if path is None:
                continue
            th, tv = int(tile[1:3]), int(tile[4:6])
            tile_r0 = (tv - pv) * tile_dim
            tile_c0 = (th - ph) * tile_dim

            r_start = max(global_r0, tile_r0)
            r_end = min(global_r0 + size, tile_r0 + tile_dim)
            c_start = max(global_c0, tile_c0)
            c_end = min(global_c0 + size, tile_c0 + tile_dim)
            if r_start >= r_end or c_start >= c_end:
                continue

            try:
                ntl, qual = self._read_slice(
                    path,
                    r_start - tile_r0, r_end - tile_r0,
                    c_start - tile_c0, c_end - tile_c0,
                )
            except Exception as exc:  # noqa: BLE001
                self.log(f"[ntl] ошибка чтения {path.name}: {exc}")
                continue

            win_r = r_start - global_r0
            win_c = c_start - global_c0
            ntl_win[win_r:win_r + ntl.shape[0], win_c:win_c + ntl.shape[1]] = ntl
            qual_win[win_r:win_r + qual.shape[0], win_c:win_c + qual.shape[1]] = qual

        return ntl_win, qual_win

    # ------------------------------------------------------ дневные метрики
    def _needed_windows(self, required: Optional[set]) -> List[str]:
        """
        Какие окна реально нужны - только под признаки из meta['X_features'].
        Если ни один признак окна не требуется, оно не считается и не читается.
        """
        all_windows = list(self.wcfg["window_half"].keys())
        if required is None:
            return all_windows
        selected = [w for w in all_windows if any(w in name for name in required)]
        return selected or all_windows

    def daily_metrics(
        self,
        day: date,
        lat: float,
        lon: float,
        windows: Optional[List[str]] = None,
        half_max: Optional[int] = None,
    ) -> Optional[Dict[str, float]]:
        tile = latlon_to_tile(lat, lon)
        row, col = tile_row_col(lat, lon, tile, int(self.wcfg["tile_dim"]))
        windows = windows or list(self.wcfg["window_half"].keys())
        if half_max is None:
            half_max = max(int(self.wcfg["window_half"][name]) for name in windows)

        ntl_win, qual_win = self._build_window(day, tile, row, col, half_max)
        if not np.isfinite(ntl_win).any():
            return None

        center = half_max
        result: Dict[str, float] = {}

        def _center(array: np.ndarray, half: int) -> np.ndarray:
            return array[center - half: center + half + 1, center - half: center + half + 1]

        for window_name in windows:
            half = int(self.wcfg["window_half"][window_name])
            stats = window_stats(
                _center(ntl_win, half),
                _center(qual_win, half),
                float(self.wcfg["pixel_size_km"]),
                float(self.wcfg["dw_sigma_km"]),
                int(self.wcfg["flag_good_max"]),
                float(self.wcfg["fill_value_cutoff"]),
            )
            result[f"frac_good_{window_name}"] = stats["frac_good"]
            if window_name == "3x3":
                result["ntl_median_3x3"] = stats["median"]
            else:
                result[f"ntl_mean_{window_name}"] = stats["mean"]
                result[f"ntl_median_{window_name}"] = stats["median"]
                result[f"ntl_p90_{window_name}"] = stats["p90"]
                result[f"ntl_dist_centroid_{window_name}"] = stats["dist_centroid_km"]
                result[f"ntl_mean_dw{window_name}"] = stats["mean_dw"]

        return result

    # ---------------------------------------------------------- агрегация
    def _days_with_primary(self, lat: float, lon: float, target_date: date) -> List[date]:
        tile = latlon_to_tile(lat, lon)
        days = [d for d in self.available_days() if d <= target_date]
        return [d for d in days if self.find_file(d, tile) is not None]

    def _ensure_days(
        self, lat: float, lon: float, target_date: date, half_max: Optional[int] = None
    ) -> None:
        """Докачивает отсутствующие тайлы за последние n_window дней (включая соседей)."""
        if not self.wcfg["auto_download"]:
            return

        n_window = int(self.wcfg["n_window"])
        tile = latlon_to_tile(lat, lon)
        have = set(self._days_with_primary(lat, lon, target_date))
        if len(have) >= n_window:
            return

        row, col = tile_row_col(lat, lon, tile, int(self.wcfg["tile_dim"]))
        if half_max is None:
            half_max = max(int(v) for v in self.wcfg["window_half"].values())
        tiles_needed = needed_tiles(tile, row, col, half_max, int(self.wcfg["tile_dim"]))

        tasks: List[Tuple[date, str]] = []
        for offset in range(0, n_window + 5):
            day = target_date - timedelta(days=offset)
            if day in have:
                continue
            for needed in tiles_needed:
                if self.find_file(day, needed) is None:
                    tasks.append((day, needed))
            if len(tasks) >= int(self.wcfg["max_auto_download_files"]):
                break

        tasks = tasks[: int(self.wcfg["max_auto_download_files"])]
        if not tasks:
            return

        self.log(f"[ntl] не хватает {len(tasks)} гранул - пробую докачать из NASA")
        by_day: Dict[date, List[str]] = {}
        for day, tile_name in tasks:
            by_day.setdefault(day, []).append(tile_name)

        downloaded = 0
        for day, tiles in by_day.items():
            try:
                downloaded += self._download_day(day, tiles)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[ntl] дозагрузка {day} не удалась: {exc}")

        if downloaded:
            self._file_cache.clear()
            self._dir_cache.clear()
            self._days_cache = None
            self.log(f"[ntl] докачано {downloaded} файлов")

    def aggregate(
        self,
        lat: float,
        lon: float,
        target_date: date,
        required: Optional[set] = None,
    ) -> Dict[str, float]:
        """
        Медианы NTL-метрик за 3 и 15 дней.

        required - множество имён признаков из meta['X_features']. Всё, чего там нет,
        не считается и не возвращается (лишние окна даже не читаются с диска).
        """
        windows = self._needed_windows(required)
        half_max = max(int(self.wcfg["window_half"][name]) for name in windows)

        self._ensure_days(lat, lon, target_date, half_max)

        days = self._days_with_primary(lat, lon, target_date)
        n_window = int(self.wcfg["n_window"])
        days = days[-n_window:]

        per_day: List[Dict[str, float]] = []
        for day in days:
            metrics = self.daily_metrics(day, lat, lon, windows=windows, half_max=half_max)
            if metrics is not None:
                per_day.append(metrics)

        n_recent = int(self.wcfg["n_recent"])
        out: Dict[str, float] = {}
        for metric in METRICS_NEEDED:
            for suffix, depth in ((f"{n_recent}d", n_recent), (f"{n_window}d", n_window)):
                key = f"{metric}_median_{suffix}"
                if required is not None and key not in required:
                    continue  # признака нет в meta.json - не нужен
                values = np.array([d.get(metric, np.nan) for d in per_day], dtype=float)
                if values.size and np.isfinite(values).any():
                    out[key] = float(np.nanmedian(values[-depth:]))
                else:
                    self.log(f"[ntl] нет данных для {key} - подставляю 0.0")
                    out[key] = 0.0

        self.log(
            f"[ntl] окна {windows}, дней с данными {len(per_day)} (из {len(days)}), "
            f"признаков {len(out)}"
        )
        return out

    # --------------------------------------------------------- дозагрузка
    def _get_session(self):
        if self._session is None:
            if self._token is None:
                self._token = read_token(self.cfg["nasa_token_file"])
            if not self._token:
                raise RuntimeError(f"не найден токен Earthdata: {self.cfg['nasa_token_file']}")
            self._session = make_session({
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/json",
            })
        return self._session

    def _cmr_files_for_day(self, day: date) -> List[dict]:
        from .net import request_json

        session = self._get_session()
        params = {
            "short_name": "VNP46A2",
            "temporal": f"{day:%Y-%m-%d}T00:00:00Z,{day:%Y-%m-%d}T23:59:59Z",
            "page_size": int(self.cfg["cmr_page_size"]),
        }
        payload = request_json(
            session, self.cfg["cmr_url"], params,
            attempts=self.cfg["http_attempts"], timeout=60, logger=self.log,
        )
        if not payload:
            return []

        files, seen = [], set()
        for entry in payload.get("feed", {}).get("entry", []):
            for link in entry.get("links", []):
                href = link.get("href", "")
                if not href or href.startswith("s3://"):
                    continue
                clean = href.split("?")[0]
                if not clean.endswith(".h5"):
                    continue
                filename = clean.split("/")[-1]
                tile_match = _TILE_RE.search(filename)
                if not tile_match or filename in seen:
                    continue
                seen.add(filename)
                files.append({"url": href, "filename": filename, "tile": tile_match.group(1)})
                break
        return files

    def _download_day(self, day: date, tiles: List[str]) -> int:
        files = [f for f in self._cmr_files_for_day(day) if f["tile"] in set(tiles)]
        if not files:
            self.log(f"[ntl] в CMR нет данных за {day} по тайлам {sorted(set(tiles))}")
            return 0

        dest_dir = self.base_dir / f"{day:%Y%j}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        session = self._get_session()
        retries = int(self.wcfg["download_retries"])

        def _one(meta: dict) -> bool:
            dest = dest_dir / meta["filename"]
            if dest.exists():
                return True
            tmp = dest.with_suffix(dest.suffix + ".part")
            for attempt in range(1, retries + 1):
                try:
                    with session.get(meta["url"], stream=True, timeout=180) as resp:
                        if resp.status_code != 200:
                            raise RuntimeError(f"HTTP {resp.status_code}")
                        with open(tmp, "wb") as handle:
                            for chunk in resp.iter_content(chunk_size=1 << 20):
                                handle.write(chunk)
                    tmp.rename(dest)
                    return True
                except Exception as exc:  # noqa: BLE001
                    if tmp.exists():
                        tmp.unlink()
                    if attempt == retries:
                        self.log(f"[ntl] не удалось скачать {meta['filename']}: {exc}")
                        return False
                    time.sleep(5 * attempt)
            return False

        done = 0
        workers = max(1, int(self.wcfg["download_workers"]))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_one, meta): meta for meta in files}
            for future in as_completed(futures):
                if future.result():
                    done += 1
        return done
