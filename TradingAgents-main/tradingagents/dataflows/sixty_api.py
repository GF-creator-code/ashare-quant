from __future__ import annotations

from datetime import datetime

import requests

from .errors import DataVendorError


BASE_URL = "https://60s-api.viki.moe/v2"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def _get_json(path: str) -> dict:
    session = requests.Session()
    session.trust_env = False
    response = session.get(f"{BASE_URL}/{path.lstrip('/')}", headers=HEADERS, timeout=20)
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != 200:
        raise DataVendorError(f"60s API returned code={payload.get('code')}: {payload.get('message')}")
    return payload.get("data") or {}


def _render_item(item) -> str:
    if isinstance(item, dict):
        title = item.get("title") or item.get("name") or item.get("content") or str(item)
        detail = item.get("detail") or item.get("desc") or item.get("summary")
        url = item.get("url") or item.get("link")
        parts = [str(title)]
        if detail:
            parts.append(str(detail))
        if url:
            parts.append(f"Link: {url}")
        return " - ".join(parts)
    return str(item)


def get_global_news(curr_date: str = None, lookback_days: int = 7, limit: int = 10) -> str:
    try:
        brief = _get_json("60s")
    except Exception as exc:
        raise DataVendorError(f"60s daily brief unavailable: {exc}") from exc

    max_items = limit or 10
    lines = [
        f"## 60s API daily macro/news brief, source date {brief.get('date') or curr_date or datetime.now().strftime('%Y-%m-%d')}",
        "",
        "This is broad China/world news context, not ticker-specific company coverage.",
    ]
    for idx, item in enumerate((brief.get("news") or [])[:max_items], start=1):
        lines.append(f"{idx}. {_render_item(item)}")
    tips = brief.get("tips")
    if tips:
        lines.append(f"\nTip: {tips}")

    try:
        ai_news = _get_json("ai-news")
        items = ai_news.get("news") or []
        if items:
            lines.append(f"\n## 60s API AI news, source date {ai_news.get('date')}")
            for idx, item in enumerate(items[: max(3, max_items // 2)], start=1):
                lines.append(f"{idx}. {_render_item(item)}")
    except Exception:
        pass

    return "\n".join(lines)


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    return (
        f"## 60s API broad news context for {ticker.upper()}, requested window {start_date} to {end_date}\n\n"
        "60s API does not provide ticker-specific equity news. Use this block only as broad macro/news context.\n\n"
        + get_global_news(end_date, 7, 15)
    )
