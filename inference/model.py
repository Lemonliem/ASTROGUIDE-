"""
Архитектура MultiInputSQM + загрузка весов + предсказание.

[ИЗМЕНЕНО] Гиперпараметры веток больше НЕ хардкодятся: они восстанавливаются из
state_dict чекпоинта. Это устраняет классическую ошибку "сохранил одну конфигурацию,
загрузил другую" (в modelV2_multi.py в лог печаталась устаревшая конфигурация
astro_hidden=100/50, а модель создавалась с 88/44).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------
# Группы признаков (ровно как в modelV2_multi.py)
# --------------------------------------------------------------------------
GROUPS: Dict[str, List[str]] = {
    "astro": [
        "moon_illumination", "moon_altitude", "moon_clearance", "moon_airmass",
        "moon_az_sin", "moon_az_cos", "moon_horizon_angle",
        "sun_altitude", "galactic_latitude_zenith", "effective_moonlight",
        "snow_x_moon", "snow_fraction", "obs_F10_7lag4d", "f107_x_darkness", "moon_x_aod",
    ],
    "weather": [
        "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
        "cloud_cover_lag1h", "cloud_cover_mid_lag1h",
        "daily_cloud_cover_mean", "daily_cloud_cover_low_mean", "daily_cloud_cover_mid_mean",
        "daily_temp_max", "relative_humidity_2m", "dew_point_2m",
        "wind_speed_10m", "surface_pressure", "aerosol_optical_depth", "daily_aod_mean",
        "precipitation", "snowfall", "daily_snowfall_mean",
        "snow_fraction", "snow_x_cloud", "snow_x_moon", "snow_x_city", "has_snow_filled",
        "cloud_x_city_low", "cloud_x_city", "moon_x_aod",
    ],
    "geo_ntl": [
        "lat", "lon", "elevation",
        "ntl_median_3x3_median_15d", "ntl_median_3x3_median_3d",
        "ntl_mean_dw10km_median_15d", "ntl_mean_dw10km_median_3d",
        "ntl_mean_10km_median_15d", "ntl_mean_10km_median_3d",
        "ntl_median_10km_median_15d", "ntl_median_10km_median_3d",
        "ntl_p90_10km_median_15d", "ntl_p90_10km_median_3d",
        "ntl_dist_centroid_10km_median_15d", "ntl_dist_centroid_10km_median_3d",
        "ntl_mean_30km_median_15d", "ntl_mean_30km_median_3d",
        "ntl_mean_dw30km_median_15d", "ntl_mean_dw30km_median_3d",
        "ntl_median_30km_median_15d", "ntl_median_30km_median_3d",
        "ntl_p90_30km_median_15d", "ntl_p90_30km_median_3d",
        "ntl_dist_centroid_30km_median_15d", "ntl_dist_centroid_30km_median_3d",
        "snow_x_city", "frac_good_10km_median_15d", "frac_good_3x3_median_15d",
        "cloud_x_city", "frac_good_10km_median_3d",
        "frac_good_30km_median_15d", "cloud_x_city_low",
    ],
    "time": ["hour_sin", "hour_cos", "day_sin", "day_cos"],
}

# Соответствие имён групп -> имена веток в state_dict
_BRANCH_KEYS = {
    "astro": "astro_branch",
    "weather": "weather_branch",
    "geo_ntl": "geo_branch",
    "time": "time_branch",
}


class MultiInputSQM(nn.Module):
    """Многоголовый MLP: 4 ветки -> конкатенация -> общая голова."""

    def __init__(
        self,
        dims: Dict[str, int],
        dropout_rate: float = 0.0,
        weather_hidden_size: int = 128,
        weather_out_size: int = 64,
        geo_ntl_hidden_size: int = 256,
        geo_ntl_out_size: int = 128,
        astro_hidden_size: int = 88,
        astro_out_size: int = 44,
        time_hidden_size: int = 16,
        time_out_size: int = 8,
        head_hidden_sizes=(512, 256),
    ):
        super().__init__()

        def _make_branch(in_features: int, hidden_size: int, out_size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_features, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.SiLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_size, out_size),
            )

        self.astro_branch = _make_branch(dims["astro"], astro_hidden_size, astro_out_size)
        self.weather_branch = _make_branch(dims["weather"], weather_hidden_size, weather_out_size)
        self.geo_branch = _make_branch(dims["geo_ntl"], geo_ntl_hidden_size, geo_ntl_out_size)
        self.time_branch = _make_branch(dims["time"], time_hidden_size, time_out_size)

        head_input_dim = astro_out_size + time_out_size + weather_out_size + geo_ntl_out_size
        head_layers: List[nn.Module] = []
        in_dim = head_input_dim
        for hidden in head_hidden_sizes:
            head_layers += [
                nn.Linear(in_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.SiLU(),
                nn.Dropout(dropout_rate),
            ]
            in_dim = hidden
        head_layers.append(nn.Linear(in_dim, 1))
        self.final_head = nn.Sequential(*head_layers)

    def forward(self, x_astro, x_weather, x_geo, x_time):
        combined = torch.cat(
            [
                self.astro_branch(x_astro),
                self.weather_branch(x_weather),
                self.geo_branch(x_geo),
                self.time_branch(x_time),
            ],
            dim=1,
        )
        return self.final_head(combined)


def _extract_state_dict(raw) -> Dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise RuntimeError("чекпоинт не похож на state_dict")
    # снимаем префиксы DataParallel / torch.compile
    cleaned = {}
    for key, value in raw.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    return cleaned


def build_model_from_state_dict(state: Dict[str, torch.Tensor]) -> MultiInputSQM:
    """Восстанавливает точную архитектуру по формам весов."""
    dims: Dict[str, int] = {}
    branch_kwargs: Dict[str, int] = {}

    for group_name, branch in _BRANCH_KEYS.items():
        first = state[f"{branch}.0.weight"]
        last = state[f"{branch}.4.weight"]
        dims[group_name] = int(first.shape[1])
        branch_kwargs[f"{group_name}_hidden_size"] = int(first.shape[0])
        branch_kwargs[f"{group_name}_out_size"] = int(last.shape[0])

    # В final_head лежат блоки [Linear, BatchNorm, SiLU, Dropout] + финальный Linear.
    # Linear отличается от BatchNorm отсутствием running_mean.
    head_linear_sizes: List[int] = []
    for key in sorted(
        (k for k in state if k.startswith("final_head.") and k.endswith(".weight")),
        key=lambda name: int(name.split(".")[1]),
    ):
        index = key.split(".")[1]
        if f"final_head.{index}.running_mean" in state:  # BatchNorm - пропускаем
            continue
        head_linear_sizes.append(int(state[key].shape[0]))

    if len(head_linear_sizes) < 2:
        raise RuntimeError(f"не удалось разобрать final_head в state_dict: {head_linear_sizes}")

    head_hidden_sizes: List[int] = head_linear_sizes[:-1]  # последний слой - выходной (1 нейрон)

    model = MultiInputSQM(
        dims=dims,
        dropout_rate=0.0,
        weather_hidden_size=branch_kwargs["weather_hidden_size"],
        weather_out_size=branch_kwargs["weather_out_size"],
        geo_ntl_hidden_size=branch_kwargs["geo_ntl_hidden_size"],
        geo_ntl_out_size=branch_kwargs["geo_ntl_out_size"],
        astro_hidden_size=branch_kwargs["astro_hidden_size"],
        astro_out_size=branch_kwargs["astro_out_size"],
        time_hidden_size=branch_kwargs["time_hidden_size"],
        time_out_size=branch_kwargs["time_out_size"],
        head_hidden_sizes=tuple(head_hidden_sizes),
    )
    model.load_state_dict(state, strict=True)
    return model


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(
    model_path,
    device: str = "auto",
    logger: Callable[[str], None] = print,
) -> MultiInputSQM:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"файл весов не найден: {path} (задай SQM_MODEL_PATH)")

    target = resolve_device(device)
    state = _extract_state_dict(torch.load(path, map_location="cpu"))
    model = build_model_from_state_dict(state).to(target)
    model.eval()

    logger(f"[model] загружено: {path.name} на {target}")
    return model


def build_groups_index(feature_names: List[str], logger: Callable[[str], None] = print) -> Dict[str, List[int]]:
    """Индексы признаков каждой группы в общем векторе X (порядок meta['X_features'])."""
    index: Dict[str, List[int]] = {}
    for group_name, features in GROUPS.items():
        positions = []
        for feature in features:
            if feature in feature_names:
                positions.append(feature_names.index(feature))
            else:
                logger(f"[model] ВНИМАНИЕ: признак '{feature}' отсутствует в meta['X_features']")
        index[group_name] = positions
    return index


@torch.no_grad()
def predict_sqm(
    model: MultiInputSQM,
    x_scaled: np.ndarray,
    groups_index: Dict[str, List[int]],
    y_mean: float,
    y_scale: float,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """
    x_scaled: (N, F) уже нормализованный StandardScaler'ом массив.
    Возвращает реальные SQM (mag/arcsec^2) длиной N.
    """
    if device is None:
        device = next(model.parameters()).device

    def _take(name: str) -> torch.Tensor:
        return torch.as_tensor(x_scaled[:, groups_index[name]], dtype=torch.float32, device=device)

    was_training = model.training
    model.eval()
    output = model(_take("astro"), _take("weather"), _take("geo_ntl"), _take("time"))
    if was_training:
        model.train()

    pred_norm = output.detach().cpu().numpy().reshape(-1)
    return pred_norm * float(y_scale) + float(y_mean)
