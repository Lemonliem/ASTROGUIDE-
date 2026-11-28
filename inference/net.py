"""HTTP-утилиты: общая сессия с ретраями, потокобезопасный rate-limit, чтение токена."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class RateLimiter:
    """Гарантирует, что между вызовами проходит не менее min_interval секунд."""

    def __init__(self, min_interval: float):
        self.min_interval = float(min_interval)
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            delta = time.monotonic() - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


def make_session(headers: Optional[dict] = None) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    if headers:
        session.headers.update(headers)
    return session


def request_json(
    session: requests.Session,
    url: str,
    params: Optional[dict] = None,
    *,
    attempts: int = 4,
    timeout: float = 60.0,
    limiter: Optional[RateLimiter] = None,
    base_delay: float = 2.0,
    logger: Callable[[str], None] = print,
) -> Optional[dict]:
    """GET с повторами. Возвращает dict или None (без исключений - инференс не должен падать)."""
    last_error = None
    for attempt in range(1, attempts + 1):
        if limiter is not None:
            limiter.wait()
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                try:
                    wait = int(resp.headers.get("Retry-After", base_delay * attempt))
                except (TypeError, ValueError):
                    wait = int(base_delay * attempt)
                logger(f"[net] 429 от {url.split('?')[0]} -> пауза {wait} с")
                time.sleep(wait)
                continue
            if resp.status_code in (401, 403):
                logger(f"[net] {resp.status_code} от {url.split('?')[0]}: проверь токен/доступ")
                return None
            last_error = f"HTTP {resp.status_code}"
            logger(f"[net] {last_error} от {url.split('?')[0]}: {resp.text[:150]}")
        except Exception as exc:  # noqa: BLE001 - намеренно ловим всё
            last_error = exc
            logger(f"[net] ошибка ({attempt}/{attempts}) {url.split('?')[0]}: {exc}")
        time.sleep(base_delay * attempt)
    logger(f"[net] не удалось получить данные: {url.split('?')[0]} ({last_error})")
    return None


def read_token(path) -> Optional[str]:
    """Читает первую непустую строку файла с токеном."""
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            token = line.strip()
            if token:
                return token
    except Exception:  # noqa: BLE001
        return None
    return None
