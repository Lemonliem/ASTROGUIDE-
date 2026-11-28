"""
Каталог звёзд и стик-фигуры созвездий.

Источники:
  • Звёзды:    либо data/stars_hyg.parquet (см. scripts/fetch_hyg.py),
                либо встроенный набор ярких звёзд + синтетический добор.
  • Созвездия: встроенный набор реальных звёзд + линии (координаты
                сегментов сохраняются, чтобы не зависеть от каталога).
"""
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from ..config import ALL_CONSTELLATIONS, MAJOR_CONSTELLATIONS

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ── Встроенный набор ярких звёзд (реальные J2000, mag ≤ 2.5) ─────────────
_STARS = {
    "sirius":     (101.287, -16.716, -1.46),
    "canopus":    ( 95.988, -52.696, -0.74),
    "arcturus":   (213.915,  19.182, -0.05),
    "rigil":      (219.900, -60.834, -0.01),
    "vega":       (279.235,  38.784,  0.03),
    "capella":    ( 79.172,  45.998,  0.08),
    "rigel":      ( 78.634,  -8.202,  0.13),
    "procyon":    (114.825,   5.225,  0.34),
    "betelgeuse": ( 88.793,   7.407,  0.50),
    "achernar":   ( 24.429, -57.237,  0.46),
    "hadar":      (210.956, -60.373,  0.61),
    "altair":     (297.696,   8.868,  0.76),
    "acrux":      (186.650, -63.099,  0.76),
    "aldebaran":  ( 68.980,  16.509,  0.85),
    "spica":      (201.298, -11.161,  0.97),
    "antares":    (247.352, -26.432,  1.06),
    "pollux":     (116.329,  28.026,  1.14),
    "fomalhaut":  (344.413, -29.622,  1.16),
    "deneb":      (310.358,  45.280,  1.25),
    "mimosa":     (191.930, -59.689,  1.25),
    "regulus":    (152.093,  11.967,  1.35),
    "castor":     (113.650,  31.888,  1.58),
    "bellatrix":  ( 81.283,   6.350,  1.64),
    "gacrux":     (187.791, -57.113,  1.64),
    "elnath":     ( 81.573,  28.608,  1.65),
    "alnilam":    ( 84.053,  -1.202,  1.69),
    "alnitak":    ( 85.190,  -1.943,  1.77),
    "shaula":     (263.402, -37.104,  1.62),
    "dubhe":      (165.932,  61.751,  1.79),
    "alioth":     (193.507,  55.960,  1.77),
    "mirfak":     ( 51.081,  49.861,  1.80),
    "alkaid":     (206.885,  49.313,  1.86),
    "polaris":    ( 37.955,  89.264,  1.98),
    "mizar":      (200.981,  54.925,  2.04),
    "saiph":      ( 86.939,  -9.670,  2.06),
    "algieba":    (154.993,  19.842,  2.01),
    "denebola":   (177.265,  14.572,  2.14),
    "sadr":       (305.557,  40.257,  2.20),
    "mintaka":    ( 83.002,  -0.299,  2.23),
    "schedar":    ( 10.127,  56.537,  2.24),
    "caph":       (  2.295,  59.150,  2.27),
    "merak":      (165.460,  56.382,  2.37),
    "phecda":     (178.458,  53.695,  2.44),
    "gienah":     (311.553,  33.970,  2.50),
    "gamma_cas":  ( 14.177,  60.717,  2.47),
    "ruchbah":    ( 21.454,  60.235,  2.68),
    "segin":      ( 28.599,  63.670,  3.38), # ← ДОБАВЛЕНО
    "albireo":    (292.680,  27.960,  3.10), # ← ДОБАВЛЕНО
    "delta_cru":  (183.786, -58.749,  2.80),
    "delta_cyg":  (296.244,  45.131,  2.87),
    "megrez":     (183.857,  57.033,  3.31),
    # Центавр
    "eps_cen":    (204.972, -53.466,  2.30),
    "menkent":    (211.671, -36.370,  2.06),
    # Цефей
    "alderamin":  (319.645,  62.586,  2.45),
    "alfirk":     (322.165,  70.561,  3.23),
    "errai":      (354.837,  77.632,  3.21),
    "iota_cep":   (342.420,  66.200,  3.50),
    "zeta_cep":   (332.714,  58.201,  3.35),
    # Лира / Лебедь
    "sulafat":    (284.736,  32.690,  3.24),
    "sheliak":    (282.520,  33.363,  3.52),
    "delta_lyr":  (283.626,  36.899,  4.30),
    "zeta_lyr":   (281.194,  37.605,  4.36),
    # Орёл
    "tarazed":    (296.565,  10.613,  2.72),
    "alshain":    (298.828,   6.407,  3.71),
    "delta_aql":  (291.375,   3.115,  3.36),
    "lambda_aql": (286.562,  -4.883,  3.44),
    # Лев
    "eta_leo":    (151.833,  16.763,  3.50),
    "adhafera":   (154.173,  23.417,  3.44),
    "rasalas":    (148.191,  26.007,  3.88),
    "eps_leo":    (146.463,  23.774,  2.98),
    "zosma":      (168.527,  20.524,  2.56),
    "chertan":    (168.560,  15.430,  3.30),
    # Близнецы
    "mebsuta":    (100.983,  25.131,  3.06),
    "tejat":      ( 95.740,  22.514,  2.88),
    "propus":     ( 93.719,  22.507,  3.28),
    "wasat":      (110.031,  21.982,  3.53),
    "alhena":     ( 99.428,  16.399,  1.93),
    # Телец
    "zeta_tau":   ( 84.411,  21.143,  3.00),
    "theta_tau":  ( 67.166,  15.871,  3.40),
    "gamma_tau":  ( 64.948,  15.628,  3.65),
    "delta_tau":  ( 65.734,  17.543,  3.76),
    "eps_tau":    ( 67.154,  19.180,  3.53),
    # Возничий
    "menkalinan": ( 89.882,  44.948,  1.90),
    "theta_aur":  ( 89.930,  37.213,  2.60),
    "iota_aur":   ( 74.248,  33.166,  2.69),
    # Большой Пёс
    "mirzam":     ( 95.675, -17.956,  1.98),
    "adhara":     (104.656, -28.972,  1.50),
    "wezen":      (107.098, -26.393,  1.84),
    "aludra":     (111.024, -29.303,  2.45),
    "furud":      ( 95.078, -30.063,  3.00),
    # Малый Пёс
    "gomeisa":    (111.788,   8.289,  2.89),
    # Персей
    "algol":      ( 47.042,  40.956,  2.10),
    "gamma_per":  ( 46.199,  53.506,  2.90),
    "delta_per":  ( 55.731,  47.788,  3.01),
    "eps_per":    ( 59.464,  40.010,  2.89),
    "zeta_per":   ( 58.533,  31.884,  2.85),
    # Пегас
    "markab":     (346.190,  15.205,  2.49),
    "scheat":     (345.944,  28.083,  2.42),
    "algenib":    (  3.309,  15.184,  2.83),
    "alpheratz":  (  2.097,  29.091,  2.06),
    # Андромеда
    "mirach":     ( 17.433,  35.621,  2.06),
    "almach":     ( 30.975,  42.330,  2.26),
    "delta_and":  (  9.832,  30.861,  3.27),
    # Овен
    "hamal":      ( 31.793,  23.463,  2.00),
    "sheratan":   ( 28.660,  20.808,  2.64),
    "mesarthim":  ( 28.383,  19.294,  3.90),
    # Волопас
    "muphrid":    (208.671,  18.398,  2.68),
    "izar":       (221.247,  27.074,  2.70),
    "rho_boo":    (217.957,  30.371,  3.60),
    "seginus":    (218.019,  38.308,  3.03),
    "nekkar":     (225.487,  40.391,  3.50),
    # Сев. Корона
    "alphecca":   (233.672,  26.715,  2.23),
    "beta_crb":   (231.957,  29.106,  3.68),
    "theta_crb":  (233.232,  31.359,  4.14),
    "gamma_crb":  (235.686,  26.296,  3.84),
    "delta_crb":  (237.185,  26.068,  4.60),
    "eps_crb":    (239.397,  26.878,  4.15),
    # Геркулес
    "kornephoros":(247.555,  21.490,  2.77),
    "zeta_her":   (250.322,  31.603,  2.81),
    "eta_her":    (250.724,  38.922,  3.50),
    "eps_her":    (255.073,  30.926,  3.92),
    "pi_her":     (258.762,  36.809,  3.16),
    "delta_her":  (258.758,  24.839,  3.14),
    "rasalgethi": (258.662,  14.390,  3.00),
    # Дева
    "zavijava":   (177.674,   1.765,  3.60),
    "porrima":    (190.415,  -1.449,  2.74),
    "vindemiatrix":(195.544, 10.959,  2.83),
    "heze":       (203.673,  -0.596,  3.37),
    # Весы
    "zubeneschamali":(229.252,-9.383, 2.61),
    "zubenelgenubi":(222.720,-16.042, 2.75),
    "zubenelhakrabi":(233.882,-14.790,3.90),
    "sigma_lib":  (226.017, -25.282,  3.30),
    # Скорпион
    "dschubba":   (240.083, -22.622,  2.32),
    "graffias":   (241.359, -19.805,  2.62),
    "pi_sco":     (239.713, -26.114,  2.89),
    "sigma_sco":  (245.297, -25.593,  2.90),
    "tau_sco":    (248.971, -28.216,  2.82),
    "eps_sco":    (252.541, -34.293,  2.29),
    "mu_sco":     (252.968, -38.047,  3.00),
    "zeta_sco":   (253.499, -42.361,  3.62),
    "eta_sco":    (258.038, -43.239,  3.33),
    "sargas":     (264.330, -42.998,  1.87),
    "iota_sco":   (266.896, -40.127,  3.00),
    "kappa_sco":  (265.622, -39.030,  2.41),
    # Стрелец
    "alnasl":     (271.452, -30.424,  2.99),
    "kaus_media": (275.249, -29.828,  2.70),
    "kaus_borealis":(276.993,-25.422, 2.80),
    "phi_sgr":    (281.414, -26.991,  3.17),
    "nunki":      (283.816, -26.297,  2.05),
    "tau_sgr":    (286.735, -27.670,  3.30),
    "ascella":    (285.653, -29.880,  2.60),
    "kaus_australis":(276.043,-34.385,1.85),
    # Козерог
    "algedi":     (304.514, -12.545,  3.57),
    "dabih":      (305.253, -14.781,  3.05),
    "psi_cap":    (311.934, -25.270,  4.10),
    "omega_cap":  (312.955, -26.919,  4.10),
    "zeta_cap":   (321.667, -22.411,  3.74),
    "nashira":    (325.023, -16.662,  3.68),
    "deneb_algedi":(326.760,-16.127,  2.87),
    # Малая Медведица
    "kochab":     (222.676,  74.156,  2.08),
    "pherkad":    (230.182,  71.834,  3.05),
    "yildun":     (263.054,  86.586,  4.36),
    "eps_umi":    (251.493,  82.037,  4.20),
    "zeta_umi":   (236.015,  77.795,  4.30),
    "eta_umi":    (244.376,  75.755,  4.95),
}


# Русские имена и краткие сведения о ярких звёздах. Для части объектов
# дополнительные справочные сведения. Изображения карточек берутся из DSS2.
STAR_NAMES_RU = {
    "sirius": "Сириус", "canopus": "Канопус", "arcturus": "Арктур",
    "rigil": "Ригиль Кентаврус", "vega": "Вега", "capella": "Капелла",
    "rigel": "Ригель", "procyon": "Процион", "betelgeuse": "Бетельгейзе",
    "achernar": "Ахернар", "hadar": "Хадар", "altair": "Альтаир",
    "acrux": "Акрукс", "aldebaran": "Альдебаран", "spica": "Спика",
    "antares": "Антарес", "pollux": "Поллукс", "fomalhaut": "Фомальгаут",
    "deneb": "Денеб", "mimosa": "Мимоза", "regulus": "Регул",
    "castor": "Кастор", "bellatrix": "Беллатрикс", "gacrux": "Гакрукс",
    "elnath": "Эльнат", "alnilam": "Альнилам", "alnitak": "Альнитак",
    "shaula": "Шаула", "dubhe": "Дубхе", "alioth": "Алиот",
}

STAR_CONSTELLATIONS = {
    "sirius": "Большой Пёс", "canopus": "Киль", "arcturus": "Волопас",
    "rigil": "Центавр", "vega": "Лира", "capella": "Возничий",
    "rigel": "Орион", "procyon": "Малый Пёс", "betelgeuse": "Орион",
    "achernar": "Эридан", "hadar": "Центавр", "altair": "Орёл",
    "acrux": "Южный Крест", "aldebaran": "Телец", "spica": "Дева",
    "antares": "Скорпион", "pollux": "Близнецы", "fomalhaut": "Южная Рыба",
    "deneb": "Лебедь", "mimosa": "Южный Крест", "regulus": "Лев",
    "castor": "Близнецы", "bellatrix": "Орион", "gacrux": "Южный Крест",
    "elnath": "Телец", "alnilam": "Орион", "alnitak": "Орион",
    "shaula": "Скорпион", "dubhe": "Большая Медведица", "alioth": "Большая Медведица",
}

STAR_DETAILS = {
    "sirius": {
        "summary": "Самая яркая звезда ночного неба. Сириус — двойная система: яркая звезда главной последовательности и тусклый белый карлик-компаньон.",
        "distance": "около 8,6 светового года", "kind": "двойная звёздная система",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Sirius_A_and_B_Hubble_photo.jpg",
        "image_page": "https://commons.wikimedia.org/wiki/File:Sirius_A_and_B_Hubble_photo.jpg",
        "image_credit": "NASA / ESA · Wikimedia Commons",
    },
    "canopus": {"summary": "Одна из самых ярких звёзд земного неба и вторая по видимой яркости после Сириуса. Это яркий жёлто-белый сверхгигант.", "distance": "около 310 световых лет", "kind": "сверхгигант"},
    "arcturus": {"summary": "Яркая оранжевая звезда и самая заметная звезда созвездия Волопаса. Арктур значительно старше Солнца и уже покинул главную последовательность.", "distance": "около 37 световых лет", "kind": "оранжевый гигант"},
    "rigil": {
        "summary": "Альфа Центавра — ближайшая к Солнцу звёздная система. Ригиль Кентаврус — одна из двух похожих на Солнце звёзд в её тесной паре.",
        "distance": "около 4,3 светового года", "kind": "звёздная система",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Bright_star_Alpha_Centauri_and_its_surroundings.jpg",
        "image_page": "https://commons.wikimedia.org/wiki/File:The_bright_star_Alpha_Centauri_and_its_surroundings.jpg",
        "image_credit": "ESO / Digitized Sky Survey 2 · CC BY 3.0",
    },
    "vega": {
        "summary": "Одна из ярчайших звёзд северного неба. Вега находится сравнительно близко к Солнцу и служит важным ориентиром в астрономии.",
        "distance": "около 25 световых лет", "kind": "бело-голубая звезда главной последовательности",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Vega_star.png",
        "image_page": "https://commons.wikimedia.org/wiki/File:Vega_star.png",
        "image_credit": "Roberto Mura · общественное достояние",
    },
    "capella": {"summary": "Капелла — не одиночная звезда, а система из нескольких звёзд. Две главные её звезды — близкая пара жёлтых гигантов.", "distance": "около 43 световых лет", "kind": "кратная звёздная система"},
    "rigel": {
        "summary": "Голубой сверхгигант в созвездии Ориона. Ригель намного горячее и ярче Солнца и входит в число самых мощных звёзд, видимых невооружённым глазом.",
        "distance": "около 860 световых лет", "kind": "голубой сверхгигант",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Rigelstar.png",
        "image_page": "https://commons.wikimedia.org/wiki/File:Rigelstar.png",
        "image_credit": "GellértEde · Wikimedia Commons",
    },
    "procyon": {"summary": "Процион — одна из ближайших к Солнцу ярких звёзд. У него есть слабый белый карлик-компаньон.", "distance": "около 11,5 светового года", "kind": "двойная звёздная система"},
    "betelgeuse": {
        "summary": "Красный сверхгигант в созвездии Ориона. Его яркость заметно меняется со временем, а размеры во много раз превосходят размеры Солнца.",
        "distance": "примерно 550–650 световых лет", "kind": "красный сверхгигант",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Betelgeuse_captured_by_ALMA.jpg",
        "image_page": "https://commons.wikimedia.org/wiki/File:Betelgeuse_captured_by_ALMA.jpg",
        "image_credit": "ALMA (ESO / NAOJ / NRAO) · CC BY 4.0",
    },
    "achernar": {"summary": "Одна из ярчайших звёзд южного неба. Ахернар вращается очень быстро, поэтому имеет заметно сплюснутую форму.", "distance": "около 140 световых лет", "kind": "горячая голубая звезда"},
    "hadar": {"summary": "Яркая голубая звезда созвездия Центавра. Хадар — горячая массивная звезда, входящая в систему из нескольких компонентов.", "distance": "около 390 световых лет", "kind": "голубая звезда"},
    "altair": {"summary": "Одна из ближайших к Солнцу ярких звёзд. Альтаир вращается очень быстро и из-за этого слегка сплюснут у полюсов.", "distance": "около 17 световых лет", "kind": "белая звезда главной последовательности"},
    "acrux": {"summary": "Самая яркая звезда созвездия Южного Креста. Акрукс представляет собой кратную звёздную систему.", "distance": "около 320 световых лет", "kind": "кратная звёздная система"},
    "aldebaran": {
        "summary": "Оранжевый гигант, визуально расположенный в области звёздного скопления Гиады. Это самая яркая звезда созвездия Тельца.",
        "distance": "около 65 световых лет", "kind": "оранжевый гигант",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Aldebaran.jpg",
        "image_page": "https://commons.wikimedia.org/wiki/File:Aldebaran.jpg",
        "image_credit": "ESA / Hubble · CC BY-SA 4.0",
    },
    "spica": {"summary": "Главная звезда созвездия Девы. Спика — тесная пара горячих массивных звёзд, которые обращаются вокруг общего центра масс.", "distance": "около 250 световых лет", "kind": "двойная система горячих звёзд"},
    "antares": {
        "summary": "Красный сверхгигант в созвездии Скорпиона. Его название означает «соперник Марса» из-за красноватого цвета.",
        "distance": "около 550 световых лет", "kind": "красный сверхгигант",
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Antares_System.jpg",
        "image_page": "https://commons.wikimedia.org/wiki/File:Antares_System.jpg",
        "image_credit": "Wikimedia Commons · Antares System",
    },
    "pollux": {"summary": "Оранжевый гигант в созвездии Близнецов. Вокруг Поллукса обнаружена планета-гигант.", "distance": "около 34 световых лет", "kind": "оранжевый гигант"},
    "fomalhaut": {"summary": "Яркая белая звезда южного неба. Фомальгаут окружён протяжённым диском пыли и обломков.", "distance": "около 25 световых лет", "kind": "белая звезда главной последовательности"},
    "deneb": {"summary": "Один из самых далёких ярких ориентиров летнего неба. Денеб — очень мощный бело-голубой сверхгигант в созвездии Лебедя.", "distance": "несколько тысяч световых лет", "kind": "бело-голубой сверхгигант"},
    "mimosa": {"summary": "Одна из четырёх главных звёзд Южного Креста. Мимоза — горячая голубая звезда.", "distance": "около 280 световых лет", "kind": "голубой гигант"},
    "regulus": {"summary": "Самая яркая звезда созвездия Льва. Регул быстро вращается и входит в систему из нескольких звёзд.", "distance": "около 79 световых лет", "kind": "голубовато-белая звезда"},
    "castor": {"summary": "Кастор — сложная система из нескольких звёзд. Даже в небольшой телескоп можно различить её главные компоненты.", "distance": "около 51 светового года", "kind": "кратная звёздная система"},
    "bellatrix": {"summary": "Голубой гигант, обозначающий одно из плеч Ориона. Название звезды переводится как «воительница».", "distance": "около 250 световых лет", "kind": "голубой гигант"},
    "gacrux": {"summary": "Красный гигант в созвездии Южного Креста. Вместе с Акруксом помогает узнавать это созвездие на южном небе.", "distance": "около 88 световых лет", "kind": "красный гигант"},
    "elnath": {"summary": "Голубовато-белая звезда на границе созвездий Тельца и Возничего. Её название связано с арабским словом «рог».", "distance": "около 130 световых лет", "kind": "голубовато-белый гигант"},
    "alnilam": {"summary": "Средняя звезда знаменитого Пояса Ориона. Альнилам — очень горячий и яркий голубой сверхгигант.", "distance": "около 2 000 световых лет", "kind": "голубой сверхгигант"},
    "alnitak": {"summary": "Восточная звезда Пояса Ориона. Альнитак — горячая массивная система, состоящая из нескольких звёзд.", "distance": "около 1 200 световых лет", "kind": "кратная звёздная система"},
    "shaula": {"summary": "Одна из ярчайших звёзд «жала» Скорпиона. Шаула — горячая многокомпонентная звёздная система.", "distance": "около 570 световых лет", "kind": "горячая кратная система"},
    "dubhe": {"summary": "Одна из двух звёзд, указывающих на Полярную звезду в Большой Медведице. Дубхе — оранжевый гигант в двойной системе.", "distance": "около 120 световых лет", "kind": "оранжевый гигант"},
    "alioth": {"summary": "Самая яркая звезда ковша Большой Медведицы. Алиот относится к белым звёздам главной последовательности.", "distance": "около 83 световых лет", "kind": "белая звезда главной последовательности"},
}

BRIGHT_STAR_LABEL_MAG_LIMIT = 2.5
STAR_INFO_MAG_LIMIT = 3.5



# Проверенные изображения, на которых отдельные звёзды разрешены
# телескопами/интерферометрами. Остальные звёзды получают снимок поля DSS2.
_STAR_OBSERVATION_IMAGES = {
    "sirius": {
        "image": "https://commons.wikimedia.org/wiki/Special:FilePath/Sirius_A_and_B_Hubble_photo.jpg",
        "page": "https://commons.wikimedia.org/wiki/File:Sirius_A_and_B_Hubble_photo.jpg",
        "credit": "NASA / ESA / H. Bond (STScI) / M. Barstow · Hubble Space Telescope",
        "description": (
            "Настоящее оптическое наблюдение телескопа Hubble: Сириус A и его слабый "
            "компаньон Сириус B. Лучи и кольца вокруг ярких объектов — артефакты оптики."
        ),
    },
    "betelgeuse": {
        "image": "https://cdn.eso.org/images/large/potw1726a.jpg",
        "page": "https://www.eso.org/public/images/potw1726a/",
        "credit": "ALMA (ESO / NAOJ / NRAO) / E. O’Gorman / P. Kervella",
        "description": (
            "Наблюдение ALMA на длине волны около 890 мкм: изображено горячее "
            "вещество нижней хромосферы Бетельгейзе. Это не снимок в видимом свете."
        ),
    },
    "antares": {
        "image": "https://cdn.eso.org/images/large/eso1726a.jpg",
        "page": "https://www.eso.org/public/images/eso1726a/",
        "credit": "ESO / K. Ohnaka · VLTI / AMBER",
        "description": (
            "Интерферометрическая реконструкция поверхности Антареса по наблюдениям "
            "VLTI в инфракрасном диапазоне (линия CO, 2,3 мкм)."
        ),
    },
}


# У этих звёзд на некоторых пластинах DSS2 встречались пересвет и артефакты.
# Для них используем дополнительные версии кадра, не меняя обычный путь v4
# для остальных объектов.
_STARS_WITH_IMAGE_FALLBACKS = {"arcturus", "vega"}


def _dss2_cutout_uri(star_id: str, *, improved_framing: bool = False) -> str | None:
    """Прямая ссылка на цветной JPEG-фрагмент DSS от STScI/MAST.

    Для проблемных кадров можно запросить размер области, совпадающий
    с пропорциями карточки, и динамический масштаб.
    """
    coordinates = _STARS.get(star_id)
    if coordinates is None:
        return None
    ra, dec, _magnitude = coordinates
    params = {
        "POS": f"{ra:.6f},{dec:.6f}",
        "SIZE": "0.16,0.12" if improved_framing else "0.16",
        "ISIZE": "480,360",
    }
    if improved_framing:
        params["ZOOM"] = "DYNAMIC"
    return (
        "https://gsss.stsci.edu/webservices/dssjpg/dss.svc/GetImage?"
        + urlencode(params)
    )


def _dss2_mast_gif_uri(star_id: str, survey: str = "phase2_gsc2") -> str | None:
    """Ссылка на GIF-вырезку одного из доступных обзоров STScI/MAST."""
    coordinates = _STARS.get(star_id)
    if coordinates is None:
        return None
    ra, dec, _magnitude = coordinates

    # MAST DSS Search принимает координаты в формате sexagesimal.
    ra_seconds = (ra % 360.0) / 15.0 * 3600.0
    ra_h = int(ra_seconds // 3600)
    ra_m = int((ra_seconds % 3600) // 60)
    ra_s = ra_seconds % 60
    dec_sign = "+" if dec >= 0 else "-"
    dec_abs = abs(dec)
    dec_d = int(dec_abs)
    dec_m = int((dec_abs - dec_d) * 60)
    dec_s = (dec_abs - dec_d - dec_m / 60) * 3600

    params = {
        "v": survey,
        "r": f"{ra_h:02d}:{ra_m:02d}:{ra_s:05.2f}",
        "d": f"{dec_sign}{dec_d:02d}:{dec_m:02d}:{dec_s:05.2f}",
        "e": "J2000",
        "h": "7.2",
        "w": "9.6",
        "f": "gif",
        "c": "none",
        "fov": "NONE",
    }
    return "https://archive.stsci.edu/cgi-bin/dss_search?" + urlencode(params)


def _image_mime_from_bytes(data: bytes) -> str | None:
    """Определяет распространённый растровый формат по сигнатуре файла."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _looks_severely_overexposed(data: bytes) -> bool:
    """Отмечает только явно испорченные почти сплошные белые/чёрные кадры.

    Проверка намеренно мягкая: не ищет звезду строго в центре и не
    отбрасывает обычные DSS-снимки с низким контрастом.
    """
    try:
        from io import BytesIO
        from PIL import Image
        with Image.open(BytesIO(data)) as source:
            source.seek(0)
            gray = np.asarray(source.convert("L"), dtype=np.uint8)
    except Exception:
        return True

    if gray.ndim != 2 or min(gray.shape) < 80:
        return True
    mean = float(gray.mean())
    std = float(gray.std())
    white_fraction = float(np.mean(gray >= 248))
    black_fraction = float(np.mean(gray <= 7))

    # Эти условия ловят именно видимые пользователем «почти белые листы»
    # и пустые чёрные поля, оставляя нормальные кадры DSS нетронутыми.
    return (
        (mean >= 226 and white_fraction >= 0.88 and std <= 48)
        or (mean <= 24 and black_fraction >= 0.90 and std <= 38)
        or std < 2.5
    )


def _repair_last_resort_dss(data: bytes) -> tuple[bytes, str]:
    """Улучшает самый последний резервный кадр, если все варианты бледные.

    Это применяется только к двум известным проблемным карточкам, а не
    ко всему каталогу. Белый фон фотонегатива преобразуется в тёмное небо.
    """
    from io import BytesIO
    from PIL import Image, ImageEnhance, ImageOps

    with Image.open(BytesIO(data)) as source:
        source.seek(0)
        image = source.convert("RGB")
    gray = np.asarray(ImageOps.grayscale(image), dtype=np.uint8)
    if float(gray.mean()) > 150:
        # У DSS-негатива небо светлое, а звёзды тёмные. Простая инверсия
        # переводит его к привычному виду «светлые звёзды на тёмном небе».
        # Сильный autocontrast здесь не используем: на почти плоских кадрах
        # он может превратить весь фон в серую заливку.
        image = ImageOps.invert(image)
    image = ImageEnhance.Contrast(image).enhance(1.08)
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue(), "image/png"


@lru_cache(maxsize=256)
def fetch_star_image(star_id: str) -> tuple[bytes, str]:
    """Загружает изображение звезды; обычные карточки работают как в v4.

    Для Арктура и Веги добавлены альтернативная рамка и несколько DSS2
    обзоров. Если все они возвращают очень бледные кадры, последний снимок
    аккуратно инвертируется/нормализуется вместо того, чтобы скрывать его.
    """
    if star_id not in _STARS:
        raise KeyError(f"Неизвестная звезда: {star_id}")

    observation = _STAR_OBSERVATION_IMAGES.get(star_id)
    candidates: list[str] = []
    if observation and observation.get("image"):
        candidates.append(observation["image"])

    if star_id in _STARS_WITH_IMAGE_FALLBACKS:
        # Сначала новый кадр с правильными пропорциями, затем точная
        # исходная конфигурация v4, чтобы сохранить прежнюю совместимость.
        improved = _dss2_cutout_uri(star_id, improved_framing=True)
        original = _dss2_cutout_uri(star_id)
        if improved:
            candidates.append(improved)
        if original:
            candidates.append(original)
        # Разные фотопластины/диапазоны: иногда одна пластина повреждена,
        # засвечена или имеет заметную границу склейки.
        for survey in (
            "phase2_gsc2",
            "poss2ukstu_red",
            "poss2ukstu_blue",
            "poss2ukstu_ir",
        ):
            url = _dss2_mast_gif_uri(star_id, survey=survey)
            if url:
                candidates.append(url)
    else:
        # Для остальных звёзд сохраняем исходный порядок и запрос v4.
        jpg_url = _dss2_cutout_uri(star_id)
        gif_url = _dss2_mast_gif_uri(star_id)
        if jpg_url:
            candidates.append(jpg_url)
        if gif_url:
            candidates.append(gif_url)

    errors = []
    first_valid_image: tuple[bytes, str] | None = None
    for url in candidates:
        request = Request(
            url,
            headers={
                "User-Agent": "AstroGuide/1.0 (educational astronomy project)",
                "Accept": "image/jpeg,image/gif,image/png,image/webp,*/*;q=0.5",
            },
        )
        try:
            with urlopen(request, timeout=8) as response:
                data = response.read(8 * 1024 * 1024 + 1)
                if len(data) > 8 * 1024 * 1024:
                    raise ValueError("Изображение превышает лимит 8 МБ")
                mime = _image_mime_from_bytes(data)
                if not mime:
                    content_type = response.headers.get_content_type()
                    raise ValueError(
                        f"Сервер вернул не изображение ({content_type})"
                    )

                if first_valid_image is None:
                    first_valid_image = (data, mime)

                # Остальным звёздам ничего не меняем. У двух проблемных
                # продолжаем поиск, только если кадр очевидно испорчен.
                if star_id in _STARS_WITH_IMAGE_FALLBACKS:
                    if _looks_severely_overexposed(data):
                        errors.append(f"{url}: пересвеченный/пустой кадр, пробуем следующий обзор")
                        continue
                return data, mime
        except Exception as exc:
            # Ошибка одного архива не должна блокировать следующий источник.
            errors.append(f"{url}: {exc}")

    # Не теряем изображение целиком: если сервисы отдали только бледные,
    # но формально корректные кадры, исправляем первый доступный вариант.
    if first_valid_image and star_id in _STARS_WITH_IMAGE_FALLBACKS:
        try:
            return _repair_last_resort_dss(first_valid_image[0])
        except Exception as exc:
            errors.append(f"обработка последнего кадра: {exc}")

    if first_valid_image:
        return first_valid_image
    raise RuntimeError("Не удалось получить изображение: " + "; ".join(errors))

def star_display_data(star_id: str, magnitude: float | None = None) -> dict:
    """Единообразные данные для подписи и всплывающей карточки звезды."""
    name = STAR_NAMES_RU.get(star_id, star_id.replace("_", " ").title())
    constellation = STAR_CONSTELLATIONS.get(star_id, "не указано")
    details = STAR_DETAILS.get(star_id, {})
    if magnitude is None and star_id in _STARS:
        magnitude = float(_STARS[star_id][2])

    summary = details.get("summary") or _STAR_FACTS_RU.get(star_id)
    if not summary:
        if magnitude is not None and magnitude <= 1.5:
            visibility = "одна из наиболее ярких звёзд"
        elif magnitude is not None and magnitude <= 2.5:
            visibility = "заметная невооружённым глазом звезда"
        else:
            visibility = "звезда, различимая невооружённым глазом при тёмном небе"
        summary = (
            f"{name} — {visibility} созвездия {constellation}. "
            "Она помогает узнавать эту область неба. Чем меньше видимая звёздная "
            "величина, тем ярче объект выглядит для наблюдателя с Земли."
        )

    # Изображение отдаёт локальный endpoint приложения. Сервер пробует
    # специальное наблюдение, затем STScI/MAST DSS JPEG и резервный GIF.
    # Так браузер не обращается к отключённой инфраструктуре CDS напрямую.
    observation = _STAR_OBSERVATION_IMAGES.get(star_id)
    image = f"/star-image/{star_id}?v=4_1" if star_id in _STARS else None
    if observation:
        image_page = observation["page"]
        image_credit = observation["credit"]
        image_description = (
            observation["description"]
            + " Если специальный архив временно недоступен, карточка "
              "автоматически использует реальный снимок звёздного поля DSS2."
        )
        image_is_survey_cutout = False
    else:
        image_page = "https://archive.stsci.edu/dss/"
        image_credit = "Digitized Sky Survey (DSS) · STScI / MAST"
        image_description = (
            "Подлинный снимок участка неба из цифрового обзора DSS2, "
            "полученный по координатам звезды. Звезда находится в центре "
            "кадра; это не фотография её поверхности."
        )
        image_is_survey_cutout = bool(image)

    return {
        "id": star_id, "name": name, "constellation": constellation,
        "summary": summary, "distance": details.get("distance"),
        "kind": details.get("kind"),
        "image": image,
        "image_is_illustration": False,
        "image_is_survey_cutout": image_is_survey_cutout,
        "image_page": image_page,
        "image_credit": image_credit,
        "image_description": image_description,
        "magnitude": magnitude,
    }


# ── Стик-фигуры (по ключам встроенных звёзд) ────────────────────────────
_CONSTELLATION_LINES = {
    "Орион": [
        ("betelgeuse", "bellatrix"), ("betelgeuse", "alnitak"),
        ("bellatrix", "mintaka"), ("alnitak", "alnilam"),
        ("alnilam", "mintaka"), ("alnitak", "saiph"),
        ("mintaka", "rigel"), ("rigel", "saiph"),
    ],
    "Большая Медведица": [
        ("dubhe", "merak"), ("merak", "phecda"), ("phecda", "megrez"),
        ("megrez", "dubhe"), ("megrez", "alioth"),
        ("alioth", "mizar"), ("mizar", "alkaid"),
    ],
    "Малая Медведица": [
        ("polaris", "yildun"), ("yildun", "eps_umi"), ("eps_umi", "zeta_umi"),
        ("zeta_umi", "eta_umi"), ("eta_umi", "pherkad"), ("pherkad", "kochab"),
        ("kochab", "zeta_umi"),
    ],
    "Кассиопея": [
        ("caph", "schedar"), ("schedar", "gamma_cas"),
        ("gamma_cas", "ruchbah"), ("ruchbah", "segin"),
    ],
    "Цефей": [
        ("alderamin", "alfirk"), ("alfirk", "errai"), ("errai", "iota_cep"),
        ("iota_cep", "zeta_cep"), ("zeta_cep", "alderamin"),
    ],
    "Южный Крест": [("acrux", "gacrux"), ("mimosa", "delta_cru")],
    "Центавр": [("rigil", "hadar"), ("hadar", "eps_cen"), ("hadar", "menkent")],
    "Лебедь": [
        ("deneb", "sadr"), ("sadr", "albireo"),
        ("gienah", "sadr"), ("sadr", "delta_cyg"),
    ],
    "Лира": [
        ("vega", "zeta_lyr"), ("zeta_lyr", "delta_lyr"), ("delta_lyr", "sulafat"),
        ("sulafat", "sheliak"), ("sheliak", "zeta_lyr"),
    ],
    "Орёл": [
        ("tarazed", "altair"), ("altair", "alshain"),
        ("altair", "delta_aql"), ("delta_aql", "lambda_aql"),
    ],
    "Лев": [
        ("regulus", "eta_leo"), ("eta_leo", "algieba"), ("algieba", "adhafera"),
        ("adhafera", "rasalas"), ("rasalas", "eps_leo"),
        ("algieba", "zosma"), ("zosma", "denebola"), ("zosma", "chertan"),
        ("chertan", "denebola"), ("chertan", "regulus"),
    ],
    "Близнецы": [
        ("castor", "mebsuta"), ("mebsuta", "tejat"), ("tejat", "propus"),
        ("pollux", "wasat"), ("wasat", "alhena"), ("mebsuta", "wasat"),
    ],
    "Телец": [
        ("zeta_tau", "aldebaran"), ("aldebaran", "theta_tau"),
        ("theta_tau", "gamma_tau"), ("gamma_tau", "delta_tau"),
        ("delta_tau", "eps_tau"), ("eps_tau", "elnath"),
    ],
    "Возничий": [
        ("capella", "menkalinan"), ("menkalinan", "theta_aur"),
        ("theta_aur", "elnath"), ("elnath", "iota_aur"), ("iota_aur", "capella"),
    ],
    "Большой Пёс": [
        ("mirzam", "sirius"), ("sirius", "wezen"), ("wezen", "adhara"),
        ("wezen", "aludra"), ("adhara", "furud"),
    ],
    "Малый Пёс": [("procyon", "gomeisa")],
    "Персей": [
        ("mirfak", "algol"), ("mirfak", "gamma_per"), ("mirfak", "delta_per"),
        ("delta_per", "eps_per"), ("eps_per", "zeta_per"),
    ],
    "Пегас": [
        ("markab", "scheat"), ("scheat", "alpheratz"),
        ("alpheratz", "algenib"), ("algenib", "markab"),
    ],
    "Андромеда": [
        ("alpheratz", "delta_and"), ("delta_and", "mirach"), ("mirach", "almach"),
    ],
    "Овен": [("hamal", "sheratan"), ("sheratan", "mesarthim")],
    "Волопас": [
        ("arcturus", "muphrid"), ("arcturus", "izar"), ("izar", "rho_boo"),
        ("arcturus", "rho_boo"), ("rho_boo", "seginus"), ("seginus", "nekkar"),
    ],
    "Северная Корона": [
        ("theta_crb", "beta_crb"), ("beta_crb", "alphecca"),
        ("alphecca", "gamma_crb"), ("gamma_crb", "delta_crb"),
        ("delta_crb", "eps_crb"),
    ],
    "Геркулес": [
        ("zeta_her", "eta_her"), ("eta_her", "pi_her"), ("pi_her", "eps_her"),
        ("eps_her", "zeta_her"), ("zeta_her", "kornephoros"),
        ("eps_her", "delta_her"), ("delta_her", "rasalgethi"),
    ],
    "Дева": [
        ("zavijava", "porrima"), ("porrima", "vindemiatrix"),
        ("porrima", "heze"), ("heze", "spica"),
    ],
    "Весы": [
        ("zubenelgenubi", "zubeneschamali"),
        ("zubeneschamali", "zubenelhakrabi"),
        ("zubenelhakrabi", "sigma_lib"), ("sigma_lib", "zubenelgenubi"),
    ],
    "Скорпион": [
        ("graffias", "dschubba"), ("dschubba", "pi_sco"), ("dschubba", "sigma_sco"),
        ("sigma_sco", "antares"), ("antares", "tau_sco"), ("tau_sco", "eps_sco"),
        ("eps_sco", "mu_sco"), ("mu_sco", "zeta_sco"), ("zeta_sco", "eta_sco"),
        ("eta_sco", "sargas"), ("sargas", "iota_sco"), ("iota_sco", "kappa_sco"),
        ("kappa_sco", "shaula"),
    ],
    "Стрелец": [
        ("alnasl", "kaus_media"), ("kaus_media", "kaus_borealis"),
        ("kaus_borealis", "phi_sgr"), ("phi_sgr", "nunki"), ("nunki", "tau_sgr"),
        ("tau_sgr", "ascella"), ("ascella", "kaus_australis"),
        ("kaus_australis", "alnasl"), ("kaus_media", "kaus_australis"),
        ("phi_sgr", "ascella"),
    ],
    "Козерог": [
        ("algedi", "dabih"), ("dabih", "psi_cap"), ("psi_cap", "omega_cap"),
        ("omega_cap", "zeta_cap"), ("zeta_cap", "deneb_algedi"),
        ("deneb_algedi", "nashira"), ("nashira", "algedi"),
    ],
}


# ── Загрузка звёзд ──────────────────────────────────────────────────────

# Дополнительные русские имена для звёзд встроенного каталога с mag <= 3.5.
# Для звёзд без традиционного собственного имени используется обозначение Bayer.
_STAR_EXTRA_NAMES_RU = {
    "mirfak": "Мирфак", "alkaid": "Алькаид", "polaris": "Полярная звезда",
    "mizar": "Мицар", "saiph": "Саиф", "algieba": "Альгиеба",
    "denebola": "Денебола", "sadr": "Садр", "mintaka": "Минтака",
    "schedar": "Шедар", "caph": "Каф", "merak": "Мерак",
    "phecda": "Фекда", "gienah": "Дженах", "gamma_cas": "Гамма Кассиопеи",
    "ruchbah": "Рухба", "delta_cru": "Дельта Южного Креста",
    "delta_cyg": "Дельта Лебедя", "eps_cen": "Эпсилон Центавра",
    "menkent": "Манкент", "alderamin": "Альдерамин", "tarazed": "Таразед",
    "eps_leo": "Эпсилон Льва", "zosma": "Зосма", "tejat": "Тейят",
    "alhena": "Альхена", "zeta_tau": "Дзета Тельца",
    "menkalinan": "Менкалинан", "theta_aur": "Тета Возничего",
    "iota_aur": "Йота Возничего", "mirzam": "Мирцам", "adhara": "Адара",
    "wezen": "Везен", "aludra": "Альудра", "furud": "Фуруд",
    "gomeisa": "Гомейза", "algol": "Алголь", "gamma_per": "Гамма Персея",
    "eps_per": "Эпсилон Персея", "zeta_per": "Дзета Персея",
    "markab": "Маркаб", "scheat": "Шеат", "algenib": "Альгениб",
    "alpheratz": "Альферац", "mirach": "Мирах", "almach": "Альмах",
    "hamal": "Хамаль", "sheratan": "Шератан", "muphrid": "Мупфрид",
    "izar": "Изар", "alphecca": "Альфекка", "kornephoros": "Корнефорос",
    "zeta_her": "Дзета Геркулеса", "rasalgethi": "Расальгети",
    "porrima": "Поррима", "vindemiatrix": "Виндемиатрикс",
    "zubeneschamali": "Зубен Эль Шемали", "zubenelgenubi": "Зубен Эль Генуби",
    "dschubba": "Джубба", "graffias": "Граффиас", "pi_sco": "Пи Скорпиона",
    "sigma_sco": "Сигма Скорпиона", "tau_sco": "Тау Скорпиона",
    "eps_sco": "Эпсилон Скорпиона", "mu_sco": "Мю Скорпиона",
    "sargas": "Саргас", "iota_sco": "Йота Скорпиона",
    "kappa_sco": "Каппа Скорпиона", "alnasl": "Альнасл",
    "kaus_media": "Каус Медиа", "kaus_borealis": "Каус Бореалис",
    "nunki": "Нунки", "ascella": "Асцелла", "kaus_australis": "Каус Аустралис",
    "deneb_algedi": "Денеб Альгеди", "kochab": "Кохаб",
    "segin": "Сегин", "albireo": "Альбирео", "megrez": "Мегрец",
    "alfirk": "Альфирк", "errai": "Эрраи", "iota_cep": "Йота Цефея",
    "zeta_cep": "Дзета Цефея", "sulafat": "Сулафат",
    "delta_aql": "Дельта Орла", "lambda_aql": "Лямбда Орла",
    "eta_leo": "Эта Льва", "adhafera": "Адхафера", "chertan": "Чертан",
    "mebsuta": "Мебсута", "propus": "Пропус", "theta_tau": "Тета Тельца",
    "delta_per": "Дельта Персея", "delta_and": "Дельта Андромеды",
    "seginus": "Сегинус", "nekkar": "Неккар", "eta_her": "Эта Геркулеса",
    "pi_her": "Пи Геркулеса", "delta_her": "Дельта Геркулеса",
    "heze": "Хезе", "sigma_lib": "Сигма Весов", "eta_sco": "Эта Скорпиона",
    "phi_sgr": "Фи Стрельца", "tau_sgr": "Тау Стрельца",
    "dabih": "Дабих", "pherkad": "Феркад",
}
STAR_NAMES_RU.update(_STAR_EXTRA_NAMES_RU)

# Привязываем недостающие звёзды к созвездиям по стик-фигурам.
# Для трёх звёзд без линий и двух звёзд на границах указано принятое созвездие.
for _constellation_name, _segments in _CONSTELLATION_LINES.items():
    for _star_a, _star_b in _segments:
        STAR_CONSTELLATIONS.setdefault(_star_a, _constellation_name)
        STAR_CONSTELLATIONS.setdefault(_star_b, _constellation_name)
STAR_CONSTELLATIONS.update({
    "canopus": "Киль", "achernar": "Эридан", "fomalhaut": "Южная Рыба",
    "elnath": "Телец", "alpheratz": "Андромеда",
})

# Несколько дополнительных индивидуальных заметок; для остальных звёзд
# формируется точная краткая справка на основе координатного каталога.
_STAR_FACTS_RU = {
    "albireo": "Альбирео — знаменитая двойная звезда в созвездии Лебедя. В телескоп её компоненты выглядят контрастными: золотистым и голубоватым.",
    "mirfak": "Мирфак — главная звезда рассеянного скопления Альфа Персея, которое также называют скоплением Мирфака.",
    "alkaid": "Алькаид находится на конце ручки ковша Большой Медведицы. Вместе с другими звёздами ковша помогает находить Полярную звезду.",
    "polaris": "Полярная звезда расположена очень близко к северному полюсу мира и поэтому почти неподвижна на ночном небе.",
    "mizar": "Мицар — известная кратная звёздная система в ручке ковша Большой Медведицы. Рядом с ней невооружённым глазом можно заметить Алькор.",
    "saiph": "Саиф отмечает юго-восточную часть фигуры Ориона и вместе с Ригелем образует пару звёзд у его ног.",
    "algieba": "Альгиеба — двойная звезда во Льве. Её компоненты можно разделить при наблюдении в небольшой телескоп.",
    "denebola": "Денебола отмечает хвост созвездия Льва. Её название происходит от арабского выражения «хвост льва».",
    "sadr": "Садр находится в центральной части астеризма Северный Крест в созвездии Лебедя.",
    "mintaka": "Минтака — западная звезда Пояса Ориона. Рядом с ней проходит небесный экватор.",
    "schedar": "Шедар — одна из главных звёзд Кассиопеи, входящая в характерную фигуру в форме буквы W.",
    "merak": "Мерак — нижняя звезда передней стенки ковша Большой Медведицы. Вместе с Дубхе указывает направление на Полярную звезду.",
    "phecda": "Фекда — одна из четырёх звёзд чаши ковша Большой Медведицы.",
    "gamma_cas": "Гамма Кассиопеи — переменная звезда, расположенная в центральной части характерной W-образной фигуры созвездия.",
    "menkent": "Манкент — заметная оранжевая звезда в северной части созвездия Центавра.",
    "alderamin": "Альдерамин — самая яркая звезда Цефея. Из-за прецессии земной оси она станет близкой к северному полюсу мира через несколько тысяч лет.",
    "tarazed": "Таразед — оранжевый гигант рядом с ярким Альтаиром; вместе они помогают узнавать созвездие Орла.",
    "zosma": "Зосма — одна из звёзд, обозначающих спину Льва в традиционной фигуре созвездия.",
    "alhena": "Альхена — одна из ярких звёзд Близнецов, отмечающая одну из ног одного из небесных близнецов.",
    "mirzam": "Мирцам восходит незадолго до Сириуса и поэтому иногда называется «предвестником» Сириуса.",
    "adhara": "Адара — одна из самых ярких звёзд Большого Пса. Она относится к горячим голубовато-белым звёздам.",
    "wezen": "Везен — жёлто-белый сверхгигант в созвездии Большого Пса.",
    "aludra": "Альудра — горячий голубой сверхгигант, расположенный в хвостовой части фигуры Большого Пса.",
    "gomeisa": "Гомейза — вторая по яркости звезда Малого Пса после Проциона.",
    "algol": "Алголь — затменная двойная система: её видимая яркость периодически уменьшается, когда одна звезда проходит перед другой.",
    "markab": "Маркаб — одна из четырёх ярких звёзд Большого квадрата Пегаса.",
    "scheat": "Шеат — красноватый полуправильный переменный гигант и одна из вершин Большого квадрата Пегаса.",
    "algenib": "Альгениб — горячая звезда, образующая юго-восточную вершину Большого квадрата Пегаса.",
    "mirach": "Мирах — красный гигант в Андромеде. Рядом с ним на тёмном небе можно искать галактику NGC 404.",
    "almach": "Альмах — красивая кратная звёздная система; в телескоп её основные компоненты имеют контрастные оттенки.",
    "hamal": "Хамаль — самая яркая звезда созвездия Овна. В древности Солнце находилось рядом с ней в период весеннего равноденствия.",
    "izar": "Изар — двойная звезда Волопаса, известная контрастом золотистого и голубовато-зелёного компонентов.",
    "alphecca": "Альфекка — самая яркая звезда Северной Короны, созвездия с узнаваемой дугой из звёзд.",
    "kornephoros": "Корнефорос — самая яркая звезда Геркулеса; её название переводится как «несущий палицу».",
    "rasalgethi": "Расальгети — красноватая полуправильная переменная звезда в созвездии Геркулеса.",
    "porrima": "Поррима — двойная система в Деве. Её компоненты обращаются вокруг общего центра масс.",
    "vindemiatrix": "Виндемиатрикс — жёлтый гигант в Деве; название связано со сбором винограда.",
    "zubeneschamali": "Зубен Эль Шемали — одна из главных звёзд Весов; её традиционное название означает «северная клешня».",
    "zubenelgenubi": "Зубен Эль Генуби — яркая звезда Весов, название которой связано с южной клешнёй Скорпиона.",
    "dschubba": "Джубба находится в области «головы» Скорпиона и входит в группу его ярких звёзд.",
    "sargas": "Саргас — яркая звезда в хвостовой части Скорпиона, одна из заметных звёзд южного неба.",
    "nunki": "Нунки — одна из самых ярких звёзд Стрельца; она отмечает часть астеризма «Чайник».",
    "kaus_australis": "Каус Аустралис — самая яркая звезда Стрельца, расположенная в нижней части фигуры лука.",
    "kochab": "Кохаб — яркая звезда Малой Медведицы. Вместе с Феркадом её называют «стражами полюса».",
}

@lru_cache(maxsize=1)
def load_stars() -> dict:
    """Возвращает координаты, величину и id встроенных ярких звёзд.

    Дополнительный каталог HYG используется для фоновых звёзд, а встроенные
    яркие звёзды сопоставляются с ним по координатам, чтобы подписи и карточки
    не зависели от наличия parquet-файла.
    """
    base_ids = list(_STARS.keys())
    base_ra = np.array([_STARS[key][0] for key in base_ids], dtype=float)
    base_dec = np.array([_STARS[key][1] for key in base_ids], dtype=float)
    base_mag = np.array([_STARS[key][2] for key in base_ids], dtype=float)

    parquet = DATA_DIR / "stars_hyg.parquet"
    if parquet.exists():
        try:
            import pandas as pd
            df = pd.read_parquet(parquet).dropna(subset=["ra", "dec", "mag"])
            extra_ra = df["ra"].to_numpy(dtype=float)
            extra_dec = df["dec"].to_numpy(dtype=float)
            extra_mag = df["mag"].to_numpy(dtype=float)
            # Оставляем в HYG только те объекты, которые не дублируют наш
            # встроенный набор подписываемых звёзд.
            keep = np.ones(len(extra_ra), dtype=bool)
            for ra0, dec0 in zip(base_ra, base_dec):
                dra = ((extra_ra - ra0 + 180.0) % 360.0) - 180.0
                distance = np.hypot(dra * np.cos(np.radians(dec0)), extra_dec - dec0)
                keep &= distance > 0.08
            ra = np.concatenate([base_ra, extra_ra[keep]])
            dec = np.concatenate([base_dec, extra_dec[keep]])
            mag = np.concatenate([base_mag, extra_mag[keep]])
            ids = np.concatenate([np.asarray(base_ids, dtype=object),
                                  np.full(int(keep.sum()), "", dtype=object)])
            return {"ra": ra, "dec": dec, "mag": mag, "id": ids}
        except Exception:
            pass  # битый parquet → используем встроенный каталог

    # Детерминированный синтетический добор нужен только для фона карты.
    n_filler = max(0, 1600 - len(base_ra))
    if n_filler:
        rng = np.random.default_rng(seed=42)
        ra_f = rng.uniform(0.0, 360.0, n_filler)
        dec_f = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, n_filler)))
        mag_f = rng.uniform(2.5, 5.0, n_filler)
        ra = np.concatenate([base_ra, ra_f])
        dec = np.concatenate([base_dec, dec_f])
        mag = np.concatenate([base_mag, mag_f])
        ids = np.concatenate([np.asarray(base_ids, dtype=object),
                              np.full(n_filler, "", dtype=object)])
    else:
        ra, dec, mag = base_ra, base_dec, base_mag
        ids = np.asarray(base_ids, dtype=object)
    return {"ra": ra, "dec": dec, "mag": mag, "id": ids}


# ── Созвездия ───────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def load_constellations() -> dict:
    """
    Возвращает:
      segments: list[(ra1, dec1, ra2, dec2, name_ru)]
      centroids: dict[name_ru] = (ra, dec)
      all_names: list[str] всех 88
      major:    set[str] главных для подписи
    """
    segments: list[tuple[float, float, float, float, str]] = []
    centroids: dict[str, tuple[float, float]] = {}

    for cname, pairs in _CONSTELLATION_LINES.items():
        ras, decs = [], []
        for a, b in pairs:
            # Защита: если вдруг звезды нет в каталоге — пропускаем отрезок
            if a not in _STARS or b not in _STARS:
                continue

            ra_a,  dec_a,  _ = _STARS[a]
            ra_b,  dec_b,  _ = _STARS[b]
            segments.append((ra_a, dec_a, ra_b, dec_b, cname))
            ras.extend([ra_a, ra_b])
            decs.extend([dec_a, dec_b])

        if ras and decs:
            # Среднее по единичным векторам корректно и для созвездий,
            # пересекающих нулевой меридиан прямого восхождения (0° / 360°).
            ra_rad = np.radians(ras)
            dec_rad = np.radians(decs)
            vx = np.cos(dec_rad) * np.cos(ra_rad)
            vy = np.cos(dec_rad) * np.sin(ra_rad)
            vz = np.sin(dec_rad)
            cx, cy, cz = np.mean(vx), np.mean(vy), np.mean(vz)
            center_ra = float(np.degrees(np.arctan2(cy, cx)) % 360.0)
            center_dec = float(np.degrees(np.arctan2(cz, np.hypot(cx, cy))))
            centroids[cname] = (center_ra, center_dec)

    return {
        "segments":  segments,
        "centroids": centroids,
        "all_names": list(ALL_CONSTELLATIONS),
        "major":     set(MAJOR_CONSTELLATIONS),
    }