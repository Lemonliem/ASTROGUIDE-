"""F10.7 (солнечный радиопоток) с лагом 4 дня - как в backFull.py."""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from .config import CONFIG


class F107Provider:
    def __init__(self, cfg: Optional[dict] = None, logger: Callable[[str], None] = print):
        self.cfg = cfg or CONFIG
        self.log = logger
        self._lookup: Optional[pd.Series] = None

    def _load(self) -> pd.Series:
        if self._lookup is not None:
            return self._lookup

        path = Path(self.cfg["f107_csv"])
        if not path.exists():
            self.log(f"[f107] файл не найден: {path} - берём 100 sfu (среднее по обучению)")
            self._lookup = pd.Series(dtype=float)
            return self._lookup

        frame = pd.read_csv(path)
        dates = pd.to_datetime(frame["date"], format="ISO8601", errors="coerce")
        if getattr(dates.dt, "tz", None) is not None:
            dates = dates.dt.tz_localize(None)
        lookup = pd.Series(
            pd.to_numeric(frame["obs_F10_7"], errors="coerce").to_numpy(),
            index=dates.dt.date,
        ).dropna()
        self._lookup = lookup.sort_index()
        self.log(f"[f107] загружено {len(self._lookup)} значений ({self._lookup.index.min()} .. {self._lookup.index.max()})")
        return self._lookup

    def value_for(self, target_date: date, lag_days: Optional[int] = None) -> float:
        """F10.7 на дату (target_date - lag_days). Если данных нет - последнее доступное."""
        lag = self.cfg["f107_lag_days"] if lag_days is None else lag_days
        lookup = self._load()
        key = target_date - timedelta(days=lag)

        if lookup.empty:
            return 100.0

        if key in lookup.index:
            return float(lookup.loc[key])

        # [ИЗМЕНЕНО] фолбэк: ближайшее прошедшее значение (раньше получался NaN)
        past = lookup[lookup.index <= key]
        if not past.empty:
            self.log(f"[f107] нет данных на {key} - используем {past.index.max()}")
            return float(past.iloc[-1])

        self.log(f"[f107] нет данных до {key} - используем первое доступное")
        return float(lookup.iloc[0])
