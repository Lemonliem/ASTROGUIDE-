# """AstroGuide — точка входа. Запуск: python app.py"""
# from sky_map.app_dash import create_app
#
# app = create_app()
# server = app.server
#
# if __name__ == "__main__":
#     app.run(debug=True, host="127.0.0.1", port=8050)

"""
Небесная карта
Запуск:  python app.py   ->  http://127.0.0.1:8050
"""
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from flask import Response

from dash import Dash, html, dcc, Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

# Импортируем логику карты из нашего модуля
from sky_map import config
from sky_map.astro.sky_state import compute_sky_state
from sky_map.viz.sky_figure import build_sky_figure
from sky_map.astro.catalog import fetch_star_image, star_display_data, _STARS, STAR_NAMES_RU
from sky_map.viz import style as sky_style

# Базовая сетка и компоненты Bootstrap
BOOTSTRAP_THEME = dbc.themes.DARKLY

COLORS = {
    "bg": "#E4F2FF",  # Основной фон всей страницы
    "paper": "#C6E7FF",  # Фон карточек, шапки и блоков
    "accent": "#82D2FF",  # Акцентный цвет: кнопки, линии, загрузка
    "text": "#1E2525",  # Основной цвет текста
    "muted": "#2C2F32",  # Приглушенный текст: подсказки, подвал
    "border": "#3A506B",  # Цвет рамок и разделителей
}

LAYOUT_STYLES = {
    "border_radius": "12px",
    "map_height": "550px",  # Увеличил высоту для удобства
    "font_family": "system-ui, -apple-system, 'Segoe UI', Montserrat, sans-serif",
}

CARD_STYLE = {
    "backgroundColor": COLORS["paper"],
    "borderColor": COLORS["border"],
    "color": COLORS["text"],
    "borderRadius": LAYOUT_STYLES["border_radius"],
}

INPUT_STYLE = {
    "backgroundColor": COLORS["bg"],
    "borderColor": COLORS["border"],
    "color": COLORS["text"],
}

# [ДОБАВЛЕНО] Разбор координат.
# Причина бага: у полей стоял type="number" + step=0.01. Браузер считает
# "58.40693" невалидным (не кратно 0.01), помечает input как :invalid и отдаёт
# в Dash пустое значение -> пользователь видел "Введите числа." / "Введите
# числовые координаты." для абсолютно нормальных координат.
# Теперь поля текстовые, а разбор делает эта функция.
_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


def _parse_coord_pair(lat_raw, lon_raw):
    """
    Разбирает пару координат. Возвращает (lat, lon) или None.

    Поддерживает:
      * точку и запятую как десятичный разделитель ("58,40693");
      * минус (в т.ч. типографский "−");
      * случай, когда обе координаты вставлены в ОДНО поле
        ("58.40693 32.67403" или "58.40693, 32.67403").
    """
    def _one(value):
        if value is None:
            return None
        text = str(value).strip().replace("\u2212", "-").replace("\u2013", "-")
        if not text:
            return None
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return None

    lat = _one(lat_raw)
    lon = _one(lon_raw)
    if lat is not None and lon is not None:
        return lat, lon

    # Фолбэк: обе координаты в одном поле
    combined = f"{lat_raw if lat_raw is not None else ''} " \
               f"{lon_raw if lon_raw is not None else ''}"
    numbers = [float(m.replace(",", ".")) for m in _NUMBER_RE.findall(combined)]
    if len(numbers) == 2:
        return numbers[0], numbers[1]
    return None

app = Dash(
    __name__,
    external_stylesheets=[BOOTSTRAP_THEME],
    title="AstroGuide",
    update_title=None,
    meta_tags=[{"name": "viewport",
                "content": "width=device-width, initial-scale=1"}],
)


def _image_unavailable_svg(star_id: str) -> bytes:
    """Видимая заглушка вместо сломанной иконки, если архив недоступен."""
    import html as html_lib
    name = html_lib.escape(STAR_NAMES_RU.get(star_id, star_id))
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360">
<defs><radialGradient id="g"><stop offset="0" stop-color="#253c5b"/><stop offset="1" stop-color="#080e19"/></radialGradient></defs>
<rect width="480" height="360" rx="18" fill="url(#g)"/>
<g fill="#dcecff" opacity=".8"><circle cx="65" cy="52" r="1.5"/><circle cx="410" cy="73" r="2"/><circle cx="370" cy="290" r="1.3"/><circle cx="96" cy="277" r="1.2"/><circle cx="260" cy="45" r="1"/><circle cx="430" cy="220" r="1"/></g>
<circle cx="240" cy="145" r="31" fill="#8ab8e8" opacity=".16"/><circle cx="240" cy="145" r="11" fill="#dcecff"/>
<text x="240" y="225" text-anchor="middle" font-family="Arial,sans-serif" font-size="20" fill="#eaf4ff">{name}</text>
<text x="240" y="258" text-anchor="middle" font-family="Arial,sans-serif" font-size="15" fill="#b3c5da">Научный архив временно недоступен</text>
<text x="240" y="284" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" fill="#8da3bd">Обновите карточку, чтобы повторить загрузку</text>
</svg>'''
    return svg.encode("utf-8")


@app.server.get("/star-image/<star_id>")
def serve_star_image(star_id: str):
    """Проксирует изображения через сервер приложения и проверяет формат."""
    if star_id not in _STARS:
        return Response("Unknown star", status=404, mimetype="text/plain")
    try:
        image_bytes, mime_type = fetch_star_image(star_id)
        return Response(
            image_bytes,
            status=200,
            mimetype=mime_type,
            headers={"Cache-Control": "public, max-age=86400"},
        )
    except Exception:
        # Не показываем сломанную иконку, но и не выдаём заглушку за фото.
        return Response(
            _image_unavailable_svg(star_id),
            status=200,
            mimetype="image/svg+xml",
            headers={"Cache-Control": "no-store"},
        )


def make_empty_fig(text="Заглушка"):
    fig = go.Figure()
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["paper"],
        font=dict(color=COLORS["muted"], size=16, family=LAYOUT_STYLES["font_family"]),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    fig.add_annotation(
        text=text,
        showarrow=False,
        font=dict(size=20, color=COLORS["muted"]),
    )
    return fig


def section_title(text, id_):
    return html.H2(
        text,
        id=id_,
        className="mb-4 pb-2 fw-bold",
        style={
            "color": COLORS["text"],
            "borderBottom": f"2px solid {COLORS['border']}",
        },
    )


# --- 1. Шапка ---------------------------------------------------------------
header = dbc.Navbar(
    dbc.Container([
        dbc.NavbarBrand(
            "🔭 AstroGuide",
            href="#top",
            style={"color": COLORS["text"], "fontWeight": "bold"},
        ),
        dbc.Nav([
            dbc.NavLink("Карта", href="#map", style={"color": COLORS["text"]}),
            dbc.NavLink("Нейросеть", href="#nn", style={"color": COLORS["text"]}),
            dbc.NavLink("О проекте", href="#about", style={"color": COLORS["text"]}),
        ], navbar=True),
    ]),
    color=COLORS["paper"],
    dark=True,
    className="mb-4 shadow-sm",
    style={"borderBottom": f"1px solid {COLORS['border']}"}, id="top",
    sticky="top",
)

# --- 2. Карта ---------------------------------------------------------------
# Добавляем элементы управления картой в map_section
time_controls = html.Div([
    html.Div("Сдвиг времени", className="small mb-1", style={"color": COLORS["muted"]}),
    dbc.ButtonGroup([
        dbc.Button("+30 мин", id="btn-add-30", color="primary", outline=True, size="sm"),
        dbc.Button("+1 час", id="btn-add-60", color="primary", outline=True, size="sm"),
        dbc.Button("+4 часа", id="btn-set-max", color="primary", outline=True, size="sm"),
        dbc.Button("Сбросить", id="btn-reset", color="warning", outline=True, size="sm"),
    ], className="mb-2 w-100"),
    html.Div("Смещение: +0 мин", id="offset-indicator", className="fw-bold small", style={"color": COLORS["accent"]}),
])

coords_controls = html.Div([
    html.Div("Координаты", className="small mb-1", style={"color": COLORS["muted"]}),
    dbc.InputGroup([
        dbc.InputGroupText("Шир."),
        dbc.Input(id="inp-lat", type="text", inputMode="decimal", debounce=True,
                  value=str(config.DEFAULT_LAT), placeholder="58.40693",
                  style=INPUT_STYLE, size="sm"),
        dbc.InputGroupText("Долг."),
        dbc.Input(id="inp-lon", type="text", inputMode="decimal", debounce=True,
                  value=str(config.DEFAULT_LON), placeholder="32.67403",
                  style=INPUT_STYLE, size="sm"),
    ], size="sm", className="mb-1"),
    html.Div(id="coords-error", className="small text-danger"),
])

map_section = dbc.Row(
    dbc.Col([
        section_title("Карта звёздного неба", "map"),
        # Хранилища для времени и координат
        dcc.Store(id="t0"),
        dcc.Store(id="offset-min"),
        dcc.Store(id="sky-camera"),

        dbc.Card(
            dbc.CardBody([
                html.Div("Слои карты", className="small mb-2",
                         style={"color": COLORS["muted"]}),
                dbc.Checklist(
                    id="layers",
                    options=[
                        {"label": "Планеты", "value": "planets"},
                        {"label": "Звёзды и подписи (до 2,5m; справки до 3,5m)", "value": "stars"},
                        {"label": "Линии созвездий", "value": "const"},
                        {"label": "Названия созвездий", "value": "const_names"},
                        {"label": "Сетка", "value": "grid"},
                        {"label": "Эклиптика", "value": "ecliptic"},
                    ],
                    value=["planets", "stars", "const", "const_names", "grid", "ecliptic"],
                    inline=True, switch=True, className="mb-3",
                ),
                # Панель управления картой
                dbc.Row([
                    dbc.Col(time_controls, md=6, className="mb-2"),
                    dbc.Col(coords_controls, md=6, className="mb-2"),
                ]),

                dcc.Loading(
                    dcc.Graph(
                        id="sky_map",
                        figure=make_empty_fig("Загрузка карты..."),
                        style={"height": LAYOUT_STYLES["map_height"]},
                        config={"displayModeBar": False, "scrollZoom": False},
                    ),
                    type="circle",
                    color=COLORS["accent"],
                ),
                html.Small(id="sky-info", className="mt-2 d-block", style={"color": COLORS["muted"]}),
            ], className="p-3"),
            style=CARD_STYLE,
        ),
    ], width=12),
    className="mb-5",
)

# Карточка яркой звезды, открывающаяся по нажатию на её маркер на карте.
star_modal = dbc.Modal(
    [
        dbc.ModalHeader(
            dbc.ModalTitle(id="star-modal-title"),
            close_button=False,
            style={"backgroundColor": "#0B121D", "color": "#EAF4FF",
                   "borderColor": COLORS["border"]},
        ),
        dbc.ModalBody(
            dbc.Row([
                dbc.Col(
                    html.Img(
                        id="star-modal-image",
                        alt="Научное изображение звезды из астрономического архива",
                        title="Источник и описание изображения указаны под снимком",
                        style={"display": "none", "width": "100%",
                               "maxHeight": "280px", "objectFit": "contain",
                               "borderRadius": "10px", "backgroundColor": "#05080F"},
                    ),
                    md=5, className="mb-3",
                ),
                dbc.Col([
                    html.Div(id="star-modal-info"),
                    html.A(id="star-modal-credit", children="", target="_blank",
                           rel="noopener noreferrer", className="small"),
                ], md=7),
            ], className="align-items-center"),
            style={"backgroundColor": "#0B121D", "color": "#EAF4FF"},
        ),
        dbc.ModalFooter(
            dbc.Button("Закрыть", id="btn-close-star-modal", color="secondary",
                       outline=True, n_clicks=0),
            style={"backgroundColor": "#0B121D", "borderColor": COLORS["border"]},
        ),
    ],
    id="star-modal", is_open=False, centered=True, size="lg",
    backdrop=True, keyboard=True,
)

# --- 3. Нейросеть (ансамбль SQM) -------------------------------------------
# Пакет inference/ лежит в корне проекта, dach/ - подпапка
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_PREDICTOR = None          # лениво загруженный ансамбль
_PREDICTOR_ERROR = None    # текст ошибки загрузки (показываем в UI, а не в консоли)
_ENSEMBLE_SIZE = None      # сколько моделей реально участвовало в последнем расчёте


def get_predictor():
    """Ленивая загрузка ансамбля: сервер стартует быстро, ошибки видны пользователю."""
    global _PREDICTOR, _PREDICTOR_ERROR
    if _PREDICTOR is not None:
        return _PREDICTOR, None
    if _PREDICTOR_ERROR is not None:
        return None, _PREDICTOR_ERROR
    try:
        from inference import SQMPredictor
        _PREDICTOR = SQMPredictor(logger=lambda _m: None)
        #_PREDICTOR.to_csv(r'testRES.csv',index=False)
        return _PREDICTOR, None
    except Exception as exc:  # noqa: BLE001
        _PREDICTOR_ERROR = f"{type(exc).__name__}: {exc}"
        return None, _PREDICTOR_ERROR


def get_metrics_preview():
    """Сводка MAE по ансамблю без загрузки весов (работает сразу при открытии страницы)."""
    try:
        from inference.ensemble import preview_metrics
        return preview_metrics()
    except Exception:  # noqa: BLE001
        return {}


def _render_metrics(info):
    """Карточка качества модели: (значение, подпись, детали)."""
    caption_default = "MAE ансамбля, mag/arcsec²"

    if not info or not info.get("n_models"):
        return "—", caption_default, html.Div("Модели не найдены. Проверьте папку mod/.")

    ensemble_mae = info.get("mae_ensemble")
    best_single = info.get("mae_individual_min")

    if ensemble_mae is not None:
        value, caption = f"{ensemble_mae:.3f}", caption_default
    elif best_single is not None:
        value = f"{best_single:.3f}"
        caption = "MAE лучшей модели, mag/arcsec² (ансамбль не оценён)"
    else:
        value, caption = "—", caption_default

    details = [html.Div(f"Моделей в ансамбле: {info['n_models']}")]
    if best_single is not None:
        details.append(html.Div(
            f"Одиночная модель: {best_single:.3f}–{info['mae_individual_max']:.3f}"
        ))
    if ensemble_mae is None:
        details.append(html.Div(
            "Запустите scripts/evaluate_ensemble.py", className="text-warning"
        ))
    else:
        if info.get("mae_ensemble_std") is not None:
            details.append(html.Div(f"σ ошибки: {info['mae_ensemble_std']:.3f}"))
        if info.get("mae_ensemble_n_test"):
            details.append(html.Div(f"Тест: {info['mae_ensemble_n_test']} точек"))
    return value, caption, details


def _sqm_figure(table):
    """Столбчатая диаграмма SQM по часам с усами разброса ансамбля."""
    hours = [f"{int(h):02d}:00" for h in table["hour_local"]]
    fig = go.Figure()

    error_y = None
    if "sqm_std" in table.columns:
        error_y = dict(
            type="data",
            array=table["sqm_std"].astype(float).tolist(),
            visible=True,
            color=COLORS["muted"],
        )

    # [ДОБАВЛЕНО] в подсказку к столбцу выводим ещё и нижнюю облачность
    customdata = None
    hover_template = "%{x}<br>SQM %{y:.2f} mag/arcsec²"
    if "cloud_cover_low" in table.columns:
        customdata = table["cloud_cover_low"].astype(float).tolist()
        hover_template += "<br>Нижняя облачность: %{customdata:.0f} %"
    hover_template += "<extra></extra>"

    fig.add_trace(go.Bar(
        x=hours,
        y=table["sqm_pred"].astype(float).tolist(),
        marker_color=COLORS["accent"],
        error_y=error_y,
        customdata=customdata,
        hovertemplate=hover_template,
    ))

    low = float(table["sqm_pred"].min()) - 1.5
    high = float(table["sqm_pred"].max()) + 1.5
    if high - low < 1.0:
        high = low + 1.0

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["paper"],
        plot_bgcolor=COLORS["paper"],
        font=dict(color=COLORS["text"], family=LAYOUT_STYLES["font_family"], size=12),
        margin=dict(l=50, r=20, t=20, b=40),
        xaxis=dict(title="Местное время"),
        yaxis=dict(title="SQM, mag/arcsec²", range=[low, high]),
        showlegend=False,
        height=320,
    )
    return fig


def _render_result(table, lat, lon):
    """
    Таблица из 5 предсказаний.

    [ИСПРАВЛЕНО] Раньше использовался dbc.Table. Тема Darkly задаёт цвет ячеек
    через CSS-переменные Bootstrap (--bs-table-color), поэтому инлайновый color
    на <table> не применялся: текст оставался белым на светлой карточке и был
    невидим. Теперь html.Table с явным цветом КАЖДОЙ ячейки.
    """
    head_style = {
        "padding": "6px 10px",
        "fontSize": "0.78rem",
        "fontWeight": "600",
        "textTransform": "uppercase",
        "letterSpacing": "0.04em",
        "color": COLORS["muted"],
        "borderBottom": f"2px solid {COLORS['border']}",
        "textAlign": "left",
        "whiteSpace": "nowrap",
    }
    cell_style = {
        "padding": "7px 10px",
        "fontSize": "0.95rem",
        "color": COLORS["text"],
        "borderBottom": f"1px solid {COLORS['border']}",
        "whiteSpace": "nowrap",
    }
    muted_cell = {**cell_style, "color": COLORS["muted"], "fontSize": "0.85rem"}
    strong_cell = {**cell_style, "fontWeight": "700", "fontSize": "1.02rem"}

    has_low_cloud = "cloud_cover_low" in table.columns

    header = html.Thead(html.Tr([
        html.Th("Час", style=head_style),
        html.Th("SQM, mag/arcsec²", style=head_style),
        html.Th("нижняя облачность, %", style=head_style),
    ]))

    rows = []
    for _, row in table.iterrows():
        # [ИЗМЕНЕНО] вместо разброса между моделями показываем прогноз нижней облачности
        low_cloud = "—"
        if has_low_cloud:
            value = row["cloud_cover_low"]
            # NaN не равен сам себе - так проверяем пропуск без импорта pandas
            if value == value:
                try:
                    low_cloud = f"{float(value):.0f} %"
                except (TypeError, ValueError):
                    low_cloud = "—"
        rows.append(html.Tr([
            html.Td(f"{int(row['hour_local']):02d}:00", style=cell_style),
            html.Td(f"{row['sqm_pred']:.2f}", style=strong_cell),
            html.Td(low_cloud, style=muted_cell),
        ]))

    best = table.loc[table["sqm_pred"].idxmax()]

    return html.Div([
        html.Div(
            f"Точка: {lat:.4f}°, {lon:.4f}°",
            className="small mb-2",
            style={"color": COLORS["muted"]},
        ),
        html.Table(
            [header, html.Tbody(rows)],
            style={
                "width": "100%",
                "borderCollapse": "collapse",
                "backgroundColor": "transparent",
                "color": COLORS["text"],
            },
        ),
        html.Div(
            f"Лучший час: {int(best['hour_local']):02d}:00 — "
            f"{best['sqm_pred']:.2f} mag/arcsec²",
            className="small fw-bold mt-2",
            style={"color": "#0A4C86"},
        ),
        html.Div(
            "Нижняя облачность — процент покрытия неба низкими облаками по прогнозу "
            "Open-Meteo на этот час. Чем выше значение, тем сильнее облака закрывают небо "
            "и тем хуже условия наблюдений. Результатам с высокой облачностью стоит использовать осторожно.",
            className="small mt-1",
            style={"color": COLORS["muted"], "fontSize": "0.75rem"},
        ),
    ])


nn_form_col = dbc.Col(
    dbc.Card(
        dbc.CardBody([
            html.Div("Координаты и дата", className="small mb-2",
                     style={"color": COLORS["muted"]}),
            dbc.InputGroup([
                dbc.InputGroupText("Шир."),
                dbc.Input(id="nn-lat", type="text", inputMode="decimal",
                          value=str(config.DEFAULT_LAT), placeholder="58.40693",
                          style=INPUT_STYLE, size="sm"),
                dbc.InputGroupText("Долг."),
                dbc.Input(id="nn-lon", type="text", inputMode="decimal",
                          value=str(config.DEFAULT_LON), placeholder="32.67403",
                          style=INPUT_STYLE, size="sm"),
            ], size="sm", className="mb-2"),
            dbc.Input(id="nn-date", type="date", value=date.today().isoformat(),
                      style=INPUT_STYLE, size="sm", className="mb-2"),
            dbc.Button(
                "Рассчитать SQM",
                id="nn-submit",
                className="mb-3 border-0 fw-semibold w-100",
                style={"backgroundColor": COLORS["accent"], "color": "#000"},
                n_clicks=0,
            ),
            dcc.Loading(
                dcc.Graph(
                    id="nn-graph",
                    figure=make_empty_fig("Укажите координаты и нажмите «Рассчитать SQM»"),
                    style={"height": "320px"},
                    config={"displayModeBar": False},
                ),
                type="circle",
                color=COLORS["accent"],
            ),
            html.Div(id="nn-result", className="mt-3"),
        ]),
        className="h-100",
        style=CARD_STYLE,
    ),
    lg=8, md=12,
)

# nn_metrics_col = dbc.Col(
#     dbc.Card(
#         dbc.CardBody([
#             html.Div("Качество модели", className="small text-uppercase mb-1",
#                      style={"color": COLORS["muted"], "letterSpacing": "0.06em"}),
#             html.Div(
#                 "—",
#                 id="nn-mae-value",
#                 style={"fontSize": "2.4rem", "fontWeight": "700",
#                        "lineHeight": "1.05", "color": COLORS["text"]},
#             ),
#             html.Div(
#                 "MAE ансамбля, mag/arcsec²",
#                 id="nn-mae-caption",
#                 className="small mb-3",
#                 style={"color": COLORS["muted"]},
#             ),
#             html.Div(id="nn-mae-details", className="small",
#                      style={"color": COLORS["muted"]}),
#             html.Hr(style={"borderColor": COLORS["border"]}),
#             html.P(
#                 "Ожидаемая погрешность при инференсе до +- 0.56 mag/arcsec²."
#                 " "
#                 "\nАнсамбль сетей MultiInputSQM предсказывает яркость ночного неба "
#                 "на ночь указаной даты 00.00-05.00. Учитываются облачность и её лаг, "
#                 "Луна и её закрытие рельефом, световое загрязнение (VIIRS), "
#                 "снежный покров и поток F10.7.",
#                 className="mb-0 small",
#                 style={"color": COLORS["muted"]},
#             ),
#         ]),
#         className="h-100",
#         style=CARD_STYLE,
#     ),
#     lg=4, md=12,
# )


NN_METRICS_MD = """
Ожидаемая погрешность при инференсе — до ±0.56 mag/arcsec².

Ансамбль сетей MultiInputSQM предсказывает яркость ночного неба
на ночь указанной даты 00:00–05:00. Учитываются:

- Облачность и её лаг;
- Луна и её закрытие рельефом;
- Световое загрязнение (VIIRS);
- Снежный покров;
- Поток F10.7.
"""

nn_metrics_col = dbc.Col(
    dbc.Card(
        dbc.CardBody([
            html.Div("Качество модели", className="small text-uppercase mb-1",
                     style={"color": COLORS["muted"], "letterSpacing": "0.06em"}),
            html.Div(
                "—",
                id="nn-mae-value",
                style={"fontSize": "2.4rem", "fontWeight": "700",
                       "lineHeight": "1.05", "color": COLORS["text"]},
            ),
            html.Div(
                "MAE ансамбля, mag/arcsec²",
                id="nn-mae-caption",
                className="small mb-3",
                style={"color": COLORS["muted"]},
            ),
            html.Div(
                id="nn-mae-details",
                className="small mb-3",
                style={"color": COLORS["muted"]},
            ),
            html.Hr(style={"borderColor": COLORS["border"]}),
            dcc.Markdown(
                NN_METRICS_MD,
                link_target="_blank",
                className="mb-0",
                style={"color": COLORS["muted"]},
            ),
        ]),
        className="h-100",
        style=CARD_STYLE,
    ),
    lg=4, md=12,
)



nn_section = html.Div([
    section_title("Нейросеть: яркость ночного неба (SQM)", "nn"),
    dbc.Row([nn_form_col, nn_metrics_col], className="g-4"),
], className="mb-5")



# --- 4. О проекте -----------------------------------------------------------
ABOUT_MD = """
**AstroGuide** — учебный проект на *Plotly Dash*.
- Интерактивная карта звёздного неба
- Модель для предсказания яркость ночного неба (SQM)
---
### Список источников

1. **Наборы данных (Data Sets)**
    - NASA Goddard Space Flight Center. (2023). *VNP46A2 - VIIRS/NPP Gap-Filled Lunar BRDF-Adjusted Nighttime Lights Daily L3 Global 15 arc second Linear Lat Lon Grid* (NPP VIIRS collection 1.0) Data set. GEO Knowledge Hub. https://doi.org/10.60566/t15xg-dmn50
    - Hall, D. K., & Riggs, G. A. (2021). *MODIS/Terra Snow Cover Daily L3 Global 500m SIN Grid* (MOD10A1, Version 61) Data Set. Boulder, Colorado USA: NASA National Snow and Ice Data Center Distributed Active Archive Center. https://doi.org/10.5067/MODIS/MOD10A1.061
    - Hall, D. K., & Riggs, G. A. (2020). *MODIS/Terra CGF Snow Cover Daily L3 Global 500m SIN Grid* (MOD10A1F, Version 61) Data Set. Boulder, Colorado USA: NASA National Snow and Ice Data Center Distributed Active Archive Center. https://doi.org/10.5067/MODIS/MOD10A1F.061
    - Shah, F. R., Peletier, R. F., Noel-Storr, J., Van Der Geest, D., Jurriens, T., Hänel, A., … Poppe, B. (2025). Beyond the clouds: Advanced data analysis of a dutch sky quality meter network. *Monthly Notices of the Royal Astronomical Society*, 542(1), 272–292. https://doi.org/10.1093/mnras/staf1200
    - Globe at Night. *Maps & Data* Data set. National Optical Astronomy Observatory. https://globeatnight.org/maps-data/ Данные распространяются на условиях лицензии Creative Commons Attribution 4.0 International (CC BY 4.0).
    - Globe at Night - Sky Brightness Monitoring Network : сайт. — URL: https://globeatnight.org/gan-mn/
    - DARKERSKY4CE Photometer Network : сайт. — URL: https://darkersky4ce.inaf.it/photometer-network/
    - Unihedron. *Sky Quality Meter Reports Database* Data set. https://unihedron.com/projects/darksky/database/

2. **API и веб-сервисы**
    - Solar Radio Flux - Solar Monitoring Program (F10.7) : набор данных. — Canadian Space Agency. — URL: https://www.spaceweather.gc.ca/solar_flux_data/daily_flux_values/fluxtable.txt
    - Open Topo Data API : сайт. — URL: https://api.opentopodata.org/v1/srtm30m
    - Zippenfenig, P. (2023). *Open-Meteo.com Weather API* Computer software. Zenodo. https://doi.org/10.5281/ZENODO.7970649
    - Light Pollution Map : сайт. — URL: https://www.lightpollutionmap.info

3. **Программное обеспечение**
    - Python 3.10.9 : программное обеспечение. — Python Software Foundation, 2022. — URL: https://www.python.org/downloads/release/python-3109/
    - Astropy Collaboration, Price-Whelan, A. M., Lim, P. L., Earl, N., et al. (2022). The Astropy Project: Sustaining and Growing a Community-oriented Open-source Project and the Latest Major Release (v5.0) of the Core Package. *The Astrophysical Journal*, 935(2), 167. https://doi.org/10.3847/1538-4357/ac7c74
    - Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., … Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems*, 32, 8024–8035. https://doi.org/10.48550/arXiv.1912.01703
    - The pandas development team. (2020). *pandas-dev/pandas: Pandas* Computer software. Zenodo. https://doi.org/10.5281/zenodo.3509134
    - Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., … Oliphant, T. E. (2020). Array programming with NumPy. *Nature*, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2
    - Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
    - Plotly Technologies Inc. (2025). *An interactive, open-source, and browser-based graphing library for Python* (Version 6.3.0) Computer software. Zenodo. https://doi.org/10.5281/zenodo.14503524
    - Plotly Technologies Inc. (2024). *A data and analytics web app framework for Python, no JavaScript required* (Version 2.18.2) Computer software. Zenodo. https://doi.org/10.5281/zenodo.14182630
    - Faculty Science Ltd. (2021). *dash-bootstrap-components* (Version 1.6.0) Computer software. GitHub. https://github.com/dbc-team/dash-bootstrap-components
    - Reitz, K. (2026). *Requests: HTTP for Humans* (Version 2.34.2) Computer software. https://requests.readthedocs.io
    - Collette, A., Kluyver, T., Caswell, T. A., et al. (2022). *h5py/h5py: 3.7.0* Computer software. Zenodo. https://doi.org/10.5281/zenodo.6575970
    - Gosselin, A. (2026). *pyhdf: Python interface to the NCSA HDF4 library* (Version 0.11.7) Computer software. GitHub. https://github.com/fhs/pyhdf
    - pyproj contributors. (2020). *Python interface to PROJ (cartographic projections and coordinate transformations library)* Computer software. Zenodo. https://doi.org/10.5281/zenodo.2592232
    - Michelfeit, J. (2026). *timezonefinder* Computer software. Zenodo. https://doi.org/10.5281/zenodo.23579731
    - Apache Arrow contributors. (2024). *Apache Arrow* (Version 15.0.0) Computer software. GitHub. https://github.com/apache/arrow
    - Clark, A., et al. (2024). *Pillow: The friendly PIL fork* (Version 10.0.0) Computer software. Zenodo. https://doi.org/10.5281/zenodo.5813885
    - Gillies, S., et al. (2023). *Rasterio: geospatial raster I/O for Python programmers* Computer software. Zenodo. https://doi.org/10.5281/zenodo.2650956
    - earthaccess contributors. (2024). *earthaccess: programmatic search and access of NASA Earthdata in Python* Computer software. Zenodo. https://doi.org/10.5281/zenodo.7786710

"""

about_section = dbc.Row(
    dbc.Col([
        section_title("О проекте", "about"),
        dbc.Card(
            dbc.CardBody(dcc.Markdown(ABOUT_MD, link_target="_blank", className="mb-0")),
            style=CARD_STYLE,
        ),
    ], lg=8, md=12),
    className="mb-5",
)

# --- 5. Подвал --------------------------------------------------------------
footer = dbc.Row(
    dbc.Col(
        html.Small("© 2026 AstroGuide · учебный проект", style={"color": COLORS["muted"]}),
        className="text-center py-4",
        style={"borderTop": f"1px solid {COLORS['border']}"},
    ),
)

app.layout = html.Div(
    [
        header,
        dbc.Container([map_section, nn_section, about_section, footer]),
        star_modal,
    ],
    style={
        "backgroundColor": COLORS["bg"],
        "color": COLORS["text"],
        "minHeight": "100vh",
        "fontFamily": LAYOUT_STYLES["font_family"],
    },
)


# ============================================================================
# CALLBACKS
# ============================================================================

# --- Callbacks для нейросети ---

@callback(
    Output("nn-mae-value", "children"),
    Output("nn-mae-caption", "children"),
    Output("nn-mae-details", "children"),
    Input("nn-mae-value", "id"),
)
def _fill_model_metrics(_):
    """Итоговая метрика MAE заполняется при загрузке страницы."""
    return _render_metrics(get_metrics_preview())


@callback(
    Output("nn-result", "children"),
    Output("nn-graph", "figure"),
    Input("nn-submit", "n_clicks"),
    State("nn-lat", "value"),
    State("nn-lon", "value"),
    State("nn-date", "value"),
    prevent_initial_call=True,
)
def _run_sqm(_n_clicks, lat, lon, date_value):
    """Запрос -> сбор данных -> ансамбль -> 5 значений SQM."""
    parsed = _parse_coord_pair(lat, lon)
    if parsed is None:
        return (dbc.Alert(
            "Не удалось разобрать координаты. Пример: широта 58.40693, долгота 32.67403.",
            color="warning", className="mb-0"), make_empty_fig("Нет данных"))
    lat_f, lon_f = parsed

    if not (-90 <= lat_f <= 90 and -180 <= lon_f <= 180):
        return (dbc.Alert("Широта от -90 до 90, долгота от -180 до 180.",
                          color="warning", className="mb-0"),
                make_empty_fig("Нет данных"))

    predictor, error = get_predictor()
    if predictor is None:
        return (dbc.Alert([html.Strong("Модель недоступна. "), error or ""],
                          color="danger", className="mb-0"),
                make_empty_fig("Модель не загружена"))

    global _ENSEMBLE_SIZE
    _ensemble = getattr(predictor, "ensemble", None)
    _ENSEMBLE_SIZE = _ensemble.size if _ensemble is not None else None

    try:
        table = predictor.predict(lat_f, lon_f, request_date=date_value)
    except Exception as exc:  # noqa: BLE001
        return (dbc.Alert(f"Ошибка расчёта: {type(exc).__name__}: {exc}",
                          color="danger", className="mb-0"),
                make_empty_fig("Ошибка расчёта"))

    if table.empty:
        return (dbc.Alert("Предсказания не получены.", color="warning", className="mb-0"),
                make_empty_fig("Нет данных"))

    return _render_result(table, lat_f, lon_f), _sqm_figure(table)


# --- Callbacks для КАРТЫ ---

# 1. Инициализация времени
@callback(
    Output("t0", "data"),
    Output("offset-min", "data", allow_duplicate=True),
    Output("offset-indicator", "children", allow_duplicate=True),
    Input("t0", "id"),
    prevent_initial_call="initial_duplicate",
)
def _init_time(_):
    return datetime.now(timezone.utc).isoformat(), 0, "Смещение: +0 мин"


# 2. Кнопки сдвига времени
@callback(
    Output("offset-min", "data", allow_duplicate=True),
    Output("offset-indicator", "children", allow_duplicate=True),
    Input("btn-add-30", "n_clicks"),
    Input("btn-add-60", "n_clicks"),
    Input("btn-set-max", "n_clicks"),
    Input("btn-reset", "n_clicks"),
    State("offset-min", "data"),
    prevent_initial_call=True,
)
def _change_offset(_a, _b, _c, _d, current):
    cur = int(current or 0)
    trig = ctx.triggered_id
    if trig == "btn-add-30":
        cur += config.TIME_STEP_MIN
    elif trig == "btn-add-60":
        cur += 60
    elif trig == "btn-set-max":
        cur = config.TIME_MAX_MIN
    elif trig == "btn-reset":
        cur = 0

    cur = max(0, min(config.TIME_MAX_MIN, cur))
    h, m = divmod(cur, 60)
    label = f"Смещение: +{h} ч {m} мин" if h else f"Смещение: +{m} мин"
    return cur, label


# 3. Валидация координат
@callback(
    Output("coords-error", "children"),
    Input("inp-lat", "value"),
    Input("inp-lon", "value"),
)
def _validate_coords(lat, lon):
    parsed = _parse_coord_pair(lat, lon)
    if parsed is None:
        return "Введите числа, например 58.40693 и 32.67403."
    lat_f, lon_f = parsed
    if not (-90 <= lat_f <= 90):
        return "Широта от -90 до 90."
    if not (-180 <= lon_f <= 180):
        return "Долгота от -180 до 180."
    return ""


# 4. Главный callback: перерисовка карты
def _camera_from_relayout(relayout_data):
    """Извлекает изменённую пользователем камеру из события Plotly."""
    if not isinstance(relayout_data, dict):
        return None
    camera = relayout_data.get("scene.camera")
    if not isinstance(camera, dict):
        scene = relayout_data.get("scene")
        camera = scene.get("camera") if isinstance(scene, dict) else None
    if isinstance(camera, dict):
        return camera

    # Поддержка формата с точечными ключами, который встречается в relayoutData.
    camera = {}
    for key, value in relayout_data.items():
        prefix = "scene.camera."
        if not key.startswith(prefix):
            continue
        parts = key[len(prefix):].split(".")
        target = camera
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return camera or None


def _merge_camera(current_camera, changed_camera):
    """Объединяет частичное событие Plotly с ранее сохранённым ракурсом."""
    merged = dict(current_camera or {})
    for key, value in (changed_camera or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    return merged or None


@callback(
    Output("sky-camera", "data"),
    Input("sky_map", "relayoutData"),
    State("sky-camera", "data"),
    prevent_initial_call=True,
)
def _remember_sky_camera(relayout_data, current_camera):
    camera = _camera_from_relayout(relayout_data)
    if not camera:
        raise PreventUpdate
    return _merge_camera(current_camera, camera)


# Перерисовка карты. Перед пересчётом берём последнюю камеру из Graph/Store,
# поэтому смена времени не возвращает пользователя к начальному ракурсу.
@callback(
    Output("sky_map", "figure"),
    Output("sky-info", "children"),
    Input("offset-min", "data"),
    Input("t0", "data"),
    Input("inp-lat", "value"),
    Input("inp-lon", "value"),
    Input("coords-error", "children"),
    Input("layers", "value"),
    State("sky_map", "relayoutData"),
    State("sky-camera", "data"),
)
def _update_sky_map(offset, t0, lat, lon, coord_err, layers, relayout_data, saved_camera):
    if not t0 or coord_err:
        raise PreventUpdate
    parsed = _parse_coord_pair(lat, lon)
    if parsed is None:
        raise PreventUpdate
    lat_f, lon_f = parsed
    if not (-90 <= lat_f <= 90 and -180 <= lon_f <= 180):
        raise PreventUpdate

    dt = datetime.fromisoformat(t0) + timedelta(minutes=int(offset or 0))
    state = compute_sky_state(dt, lat_f, lon_f)
    camera = _merge_camera(saved_camera, _camera_from_relayout(relayout_data))
    fig = build_sky_figure(state, set(layers or []), camera=camera)

    sun = next((p for p in state["planets"] if p["key"] == "sun"), None)
    moon = next((p for p in state["planets"] if p["key"] == "moon"), None)
    info = (f"UTC {dt.strftime('%Y-%m-%d %H:%M')} · "
            f"Шир: {lat_f:.2f}°, Долг: {lon_f:.2f}°")
    if sun:
        info += f" · Солнце: выс {sun['alt']:+.1f}°"
    if moon:
        info += f" · Луна: выс {moon['alt']:+.1f}°"
    info += " · Нажмите на подписанную звезду или наведите курсор на менее яркую, чтобы открыть справку."
    return fig, info


@callback(
    Output("star-modal", "is_open"),
    Output("star-modal-title", "children"),
    Output("star-modal-info", "children"),
    Output("star-modal-image", "src"),
    Output("star-modal-image", "style"),
    Output("star-modal-credit", "children"),
    Output("star-modal-credit", "href"),
    Input("sky_map", "clickData"),
    Input("btn-close-star-modal", "n_clicks"),
    State("star-modal", "is_open"),
    prevent_initial_call=True,
)
def _show_star_card(click_data, close_clicks, is_open):
    if ctx.triggered_id == "btn-close-star-modal":
        return False, no_update, no_update, no_update, no_update, no_update, no_update
    if not click_data or not click_data.get("points"):
        raise PreventUpdate

    point = click_data["points"][0]
    customdata = point.get("customdata")
    if isinstance(customdata, (list, tuple)) and customdata:
        star_id = customdata[0]
        try:
            magnitude = float(customdata[1]) if len(customdata) > 1 else None
        except (TypeError, ValueError):
            magnitude = None
    else:
        star_id, magnitude = customdata, None
    if not star_id:
        raise PreventUpdate
    info = star_display_data(str(star_id), magnitude)

    detail_rows = [
        html.P(info["summary"], className="mb-3"),
        html.P([html.Strong("Созвездие: "), info["constellation"]], className="mb-1"),
    ]
    if info.get("kind"):
        detail_rows.append(html.P([html.Strong("Тип: "), info["kind"]], className="mb-1"))
    if info.get("distance"):
        detail_rows.append(html.P([html.Strong("Расстояние: "), info["distance"]], className="mb-1"))
    detail_rows.append(html.P([
        html.Strong("Видимая звёздная величина: "),
        f"{magnitude:.2f}" if magnitude is not None else "см. каталог",
    ], className="mb-1"))
    if info.get("image_description"):
        detail_rows.append(html.P(
            [html.Strong("Об изображении: "), info["image_description"]],
            className="small text-muted mt-2 mb-1",
        ))
    details = html.Div(detail_rows)

    image_url = info["image"]
    image_style = {
        "display": "block", "width": "100%", "maxHeight": "280px",
        "objectFit": "contain", "borderRadius": "10px",
        "backgroundColor": "#05080F",
    }
    credit = "Источник изображения: " + (
        info.get("image_credit") or "DSS2 · Digitized Sky Survey"
    ) + " · открыть оригинал"
    credit_href = info.get("image_page")
    return True, info["name"], details, image_url or "", image_style, credit, credit_href


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)