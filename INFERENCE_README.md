# Инференс SQM (production) + ансамбль + сайт

Пакет `inference/` + CLI `run_inference.py` + веб-интерфейс `dach/`.
Один вызов = 5 предсказаний (текущий локальный час и +1…+4).

## Качество модели

| Метрика | Значение |
|---|---|
| MAE одной модели (33 шт.) | 0.506 – 0.522 |
| **MAE ансамбля (33 модели)** | **0.5048** mag/arcsec² |
| RMSE ансамбля | 0.7827 |
| Тестовая выборка | 55 704 точки |

Ансамбль усредняет выходы всех сетей и даёт выигрыш относительно лучшей одиночной
модели (0.5048 против 0.506). Дополнительно возвращается `sqm_std` — стандартное
отклонение между моделями, т.е. оценка неопределённости предсказания.

Пересчитать метрики (например, после добавления новых моделей):

```bash
python scripts/evaluate_ensemble.py --out ensemble_metrics.json
```

Скрипт читает тестовый сплит `sqm_nowcasting_dataset.pt`, считает MAE каждой модели
и MAE ансамбля и пишет `ensemble_metrics.json`. Именно этот файл показывает сайт.

## Установка

```bash
pip install -r requirements_inference.txt      # для CLI
pip install -r dach/requirements.txt           # для сайта
```

## Запуск CLI

```bash
python run_inference.py --lat 60.04284 --lon 30.42646
python run_inference.py --lat 60.04284 --lon 30.42646 --date 2026-11-24
python run_inference.py --request test_request.csv
python run_inference.py --request test_request.csv --json-out out.json
python run_inference.py --lat 55.75 --lon 37.61 --hours 0,1,2,3,4,5

# ограничить ансамбль (например, 5 лучшими моделями)
python run_inference.py --lat 60.04 --lon 30.43 --max-models 5
# одна конкретная модель
python run_inference.py --lat 60.04 --lon 30.43 --model mod/multi_input908480_..._testMAE0.506.pth
```

Вывод:

```
Ансамбль: 33 модел(ей) | MAE отдельной: 0.506..0.522 | MAE ансамбля: 0.505 mag/arcsec^2 (ensemble_metrics.json)

 hour_local                  ldt                        utc  sqm_pred  sqm_std  sun_altitude  moon_altitude  moon_illumination
          0  2026-11-24 00:00:00  2026-11-23 21:00:00+00:00    21.183    0.041        -49.64          52.21              0.990
          ...
```

## Пакетный инференс по CSV (batch)

Скрипт [`scripts/batch_predict.py`](scripts/batch_predict.py) + конфиг
[`scripts/batch_config.py`](scripts/batch_config.py).

**Запуск без аргументов** (кнопка Run / Shift+F10 в IDE) — все настройки берутся из
`scripts/batch_config.py`:

```bash
python scripts/batch_predict.py
```

Что нужно поменять в `batch_config.py` перед первым запуском:

| Параметр | Смысл |
|---|---|
| `input` / `output` | пути к CSV (по умолчанию `data/sqm_input.csv` / `data/sqm_output.csv`) |
| `vnp46a2_dir`, `mod10a1f_dir`, `f107_csv` | архивы данных |
| `nasa_token_file` | токен Earthdata для дозагрузки VNP46A2 |
| `model_dir`, `meta` | ансамбль и `meta.json` |
| `max_downloads` | лимит дозагрузки гранул (0 = без лимита) |
| `horizon_mode` | `auto` / `exact` / `profile` / `off` |

Вход: `lat, lon, UTC, LDT, SQM`. Выход: те же колонки + все признаки из
`meta['X_features']` + `SQM_pred` + `sqm_std`.

Время в файле может быть любым (не только 00–05): астрономия и погода считаются
ровно на указанный момент. Отсутствующие гранулы VNP46A2/MOD10A1F **скачиваются**
в те же подпапки `INF/...` и не удаляются.

CLI-аргументы работают и перекрывают конфиг:

```bash
python scripts/batch_predict.py --input in.csv --output out.csv
python scripts/batch_predict.py --config my.json --limit 20
python scripts/batch_predict.py --print-config
```

### Диагностика пропусков (NaN -> среднее по обучению)

Недостающие признаки не роняют расчёт: они заменяются средним по обучению
(`(x - mean) / scale` при `x = mean` даёт 0). Чтобы видеть, что именно подставлено,
в лог выводятся два сообщения:

```
[features] 11 значений были NaN -> заменены средним по обучению
           (строк затронуто: 4 из 4): cloud_cover=3, snow_x_cloud=3, cloud_x_city=3,
           moon_x_aod=1, aerosol_optical_depth=1
[nan] признаки с пустыми значениями (заменены средним по обучению): aerosol_optical_depth=12
[nan] в выходном CSV эти ячейки оставлены пустыми — можно отфильтровать
```

* `[features]` — по каждой колонке `meta['X_features']` (включая производные
  `snow_x_cloud`, `cloud_x_city`, `moon_x_aod` и т.п.) указано число замен;
* `[nan]` — сводка по сырым признакам в выходном CSV;
* в самом выходном CSV значения **не** заполняются — пустые ячейки видны как есть,
  поэтому конкретные строки ищутся обычным фильтром:

```python
import pandas as pd
d = pd.read_csv("out.csv")
bad = d[d[["aerosol_optical_depth", "daily_aod_mean"]].isna().any(axis=1)]
print(bad[["lat", "lon", "LDT", "SQM_pred"]])
```

Причины обычно: нет гранулы VNP46A2 на дату (`--no-download`), нет снега
MOD10A1F, отсутствует час в прогнозе погоды (лаг облачности тогда заполняется
шумом, а не средним), пустая колонка в `meta` (тогда пишется
`[features] ВНИМАНИЕ: не собраны признаки [...]`).

## Запуск сайта

```bash
cd dach
python app.py     # http://127.0.0.1:8050
```

Раздел «Нейросеть» — координаты + дата → кнопка «Рассчитать SQM» → график и таблица
на 5 часов. Рядом карточка с итоговым MAE ансамбля.

## Конфигурация (переменные окружения)

| Переменная | Смысл |
|---|---|
| `SQM_MODEL_DIR` | папка с моделями ансамбля (по умолчанию `mod/`) |
| `SQM_MODEL_GLOB` | маска файлов (по умолчанию `*.pth`) |
| `SQM_MAX_MODELS` | сколько моделей брать (0 = все, отбор по лучшему MAE) |
| `SQM_METRICS_JSON` | файл с MAE ансамбля (по умолчанию `ensemble_metrics.json`) |
| `SQM_META_JSON` | путь к `sqm_nowcasting_meta.json` |
| `SQM_DATASET_PT` | тестовый сплит для `evaluate_ensemble.py` |
| `SQM_VNP46A2_DIR` | архив VNP46A2 (`<dir>/<YYYYDDD>/*.h5`) |
| `SQM_MOD10A1F_DIR` | архив MOD10A1F (`MOD10A1F.A<YYYYDDD>.hXXvYY.*.hdf`) |
| `SQM_F107_CSV` | `f10_7_obs_daily.csv` |
| `SQM_NASA_TOKEN_FILE` | токен Earthdata (LAADS) |
| `SQM_DEM_TIF` | локальный DEM GeoTIFF (EPSG:4326) вместо OpenTopoData |
| `SQM_LAG_MIDNIGHT_MODE` | `real` (по умолчанию) / `noise` |
| `SQM_DEVICE` | `auto` / `cpu` / `cuda` |

## Как библиотека

```python
from inference import SQMPredictor

predictor = SQMPredictor()                      # грузит 33 модели один раз
table = predictor.predict(60.04284, 30.42646)   # DataFrame: hour_local, sqm_pred, sqm_std, ...
print(predictor.model_metrics())                # {'n_models': 33, 'mae_ensemble': 0.5048, ...}
```

## Что важно знать

* **Набор признаков диктует `meta.json`.** Всё, чего нет в `X_features`, не считается
  и не читается с диска (например, окно 30 км не откроется, если 30-км признаки не нужны).
* **Архитектура восстанавливается из `state_dict`** — гиперпараметры веток и головы
  берутся из форм весов. Ничего не нужно синхронизировать вручную.
* **Денормализация**: `pred_real = pred_norm * scaler_y_scale + scaler_y_mean` из `meta.json`.
* **Порядок признаков** — строго `meta['X_features']`; пропуски подставляются средним
  по обучающей выборке (после нормализации = 0.0), инференс не падает.
* **Окна NTL** — квадратные: 3×3 px, 21×21 px (~10.5 км), 61×61 px (~30.5 км).
  Читается только нужный срез (до 61×61 px), а не тайл 2400×2400 целиком.
* **Граница тайлов**: если окно выходит за тайл, автоматически подхватываются соседние
  тайлы (`needed_tiles()` + `_build_window()`), при дозагрузке они тоже качаются.
* **Погода только прогнозная**: `api.open-meteo.com/v1/forecast`, резерв —
  `historical-forecast-api.open-meteo.com` (архив прогнозных прогонов). Реанализ не используется.
* **Дозагрузка**: если тайла VNP46A2/MOD10A1F нет на диске, он качается
  (CMR + токен Earthdata / `earthaccess`). Отключается в `CONFIG[...]['auto_download']`.

## Структура

| Файл | Назначение |
|---|---|
| [`run_inference.py`](run_inference.py) | CLI |
| [`inference/config.py`](inference/config.py) | конфигурация |
| [`inference/ensemble.py`](inference/ensemble.py) | ансамбль + MAE |
| [`inference/pipeline.py`](inference/pipeline.py) | оркестратор `SQMPredictor` |
| [`inference/ntl.py`](inference/ntl.py) | VNP46A2 |
| [`inference/snow.py`](inference/snow.py) | MOD10A1F |
| [`inference/weather.py`](inference/weather.py) | Open-Meteo |
| [`inference/astronomy.py`](inference/astronomy.py) | astropy |
| [`inference/geo.py`](inference/geo.py) | рельеф и горизонт |
| [`inference/features.py`](inference/features.py) | матрица признаков |
| [`inference/model.py`](inference/model.py) | `MultiInputSQM` |
| [`scripts/evaluate_ensemble.py`](scripts/evaluate_ensemble.py) | MAE на тесте |
| [`dach/app.py`](dach/app.py) | сайт Dash |
