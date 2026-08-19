from __future__ import annotations

from datetime import datetime
import html
from io import StringIO
import json
import re
import time
from typing import Annotated
import urllib.parse

import pandas as pd
import requests as std_requests
from dateutil.relativedelta import relativedelta
from parsel import Selector
from stockstats import wrap

try:
    from curl_cffi import requests as curl_requests
except Exception:  # pragma: no cover - fallback for minimal environments
    curl_requests = None


KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
QUOTE_URL = "https://push2.eastmoney.com/api/qt/stock/get"
FINANCIAL_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
SEARCH_URL = "https://search-api-web.eastmoney.com/search/jsonp"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}


def _http_get(url: str, *, params: dict | None = None, timeout: int = 20):
    last_exc = None
    for attempt in range(3):
        try:
            if curl_requests is not None:
                try:
                    return curl_requests.get(
                        url,
                        params=params,
                        headers=HEADERS,
                        timeout=timeout,
                        impersonate="chrome",
                    )
                except Exception as exc:
                    last_exc = exc
            return std_requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        except Exception as exc:
            last_exc = exc
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    raise last_exc


def is_a_share_symbol(symbol: str) -> bool:
    raw = symbol.strip().upper()
    if raw.startswith(("SH", "SZ", "BJ")):
        raw = raw[2:]
    if "." in raw:
        code, suffix = raw.split(".", 1)
        return suffix in {"SH", "SZ", "BJ"} and code.isdigit() and len(code) == 6
    return raw.isdigit() and len(raw) == 6


def _secid(symbol: str) -> tuple[str, str]:
    raw = symbol.strip().upper()
    if raw in {"000300.SH", "SH000300", "CSI300", "沪深300"}:
        return "000300", "1.000300"
    if raw in {"000001.SH", "SH000001", "上证指数"}:
        return "000001", "1.000001"
    if raw in {"399001.SZ", "SZ399001", "深证成指"}:
        return "399001", "0.399001"
    if raw in {"399006.SZ", "SZ399006", "创业板指"}:
        return "399006", "0.399006"
    if raw.startswith(("SH", "SZ", "BJ")):
        suffix = raw[:2]
        code = raw[2:]
    elif "." in raw:
        code, suffix = raw.split(".", 1)
    else:
        code = raw
        suffix = "SH" if code.startswith(("5", "6", "9")) else "SZ"

    market = "1" if suffix == "SH" or code.startswith(("5", "6", "9")) else "0"
    return code, f"{market}.{code}"


def _stock_code(symbol: str) -> str:
    return _secid(symbol)[0]


def _compact_date(value: str) -> str:
    return datetime.strptime(value, "%Y-%m-%d").strftime("%Y%m%d")


def _fetch_daily(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    code, secid = _secid(symbol)
    params = {
        "secid": secid,
        "klt": "101",
        "fqt": "1",
        "beg": _compact_date(start_date),
        "end": _compact_date(end_date),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
    }
    response = _http_get(KLINE_URL, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") or {}
    klines = data.get("klines") or []
    if not klines:
        raise ValueError(f"No Eastmoney daily data returned for {symbol} ({code}).")

    rows = []
    for line in klines:
        values = line.split(",")
        rows.append(
            {
                "Date": values[0],
                "Open": values[1],
                "Close": values[2],
                "High": values[3],
                "Low": values[4],
                "Volume": values[5],
                "Amount": values[6],
                "AmplitudePct": values[7],
                "ChangePct": values[8],
                "Change": values[9],
                "TurnoverPct": values[10],
            }
        )

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    numeric_columns = [col for col in df.columns if col != "Date"]
    df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    return df.dropna(subset=["Date", "Close"])


def fetch_close_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    return _fetch_daily(symbol, start_date, end_date)[["Date", "Close"]].copy()


def _scaled_quote(value):
    if value in (None, "-", ""):
        return None
    try:
        return float(value) / 100
    except (TypeError, ValueError):
        return None


def get_quote_snapshot(symbol: str) -> dict:
    """Return the latest Eastmoney quote snapshot for an A-share symbol."""
    _, secid = _secid(symbol)
    params = {
        "secid": secid,
        "fields": "f43,f44,f45,f46,f47,f48,f57,f58,f60,f86,f168,f169,f170,f162,f167",
    }
    response = _http_get(QUOTE_URL, params=params, timeout=20)
    response.raise_for_status()
    data = response.json().get("data") or {}
    ts = data.get("f86")
    quote_time = ""
    if ts:
        try:
            quote_time = datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError, OSError):
            quote_time = str(ts)
    return {
        "code": data.get("f57") or _stock_code(symbol),
        "name": data.get("f58") or symbol.upper(),
        "last": _scaled_quote(data.get("f43")),
        "open": _scaled_quote(data.get("f46")),
        "high": _scaled_quote(data.get("f44")),
        "low": _scaled_quote(data.get("f45")),
        "previous_close": _scaled_quote(data.get("f60")),
        "change": _scaled_quote(data.get("f169")),
        "change_pct": _scaled_quote(data.get("f170")),
        "turnover_pct": _scaled_quote(data.get("f168")),
        "volume": data.get("f47"),
        "amount": data.get("f48"),
        "dynamic_pe": _scaled_quote(data.get("f162")),
        "pb": _scaled_quote(data.get("f167")),
        "quote_time": quote_time,
        "retrieved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def build_trade_plan_snapshot(symbol: str, end_date: str) -> dict:
    """Build a deterministic A-share technical snapshot and reference levels."""
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    start_dt = end_dt - relativedelta(days=420)
    daily = _fetch_daily(symbol, start_dt.strftime("%Y-%m-%d"), end_date)
    quote = get_quote_snapshot(symbol)

    stock_df = daily[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    stats = wrap(stock_df)
    stats["Date"] = pd.to_datetime(stats["Date"])
    for column in ["close_5_sma", "close_10_sma", "close_20_sma", "close_60_sma", "rsi", "macd", "macds", "macdh", "atr"]:
        stats[column]

    latest = stats.iloc[-1]
    latest_date = pd.to_datetime(latest["Date"]).strftime("%Y-%m-%d")
    close = float(latest["close"])
    high_20 = float(stats.tail(20)["high"].max())
    low_20 = float(stats.tail(20)["low"].min())
    high_60 = float(stats.tail(60)["high"].max())
    low_60 = float(stats.tail(60)["low"].min())
    atr = float(latest["atr"]) if pd.notna(latest["atr"]) else max(close * 0.025, 0.01)
    ma20 = float(latest["close_20_sma"]) if pd.notna(latest["close_20_sma"]) else close
    ma60 = float(latest["close_60_sma"]) if pd.notna(latest["close_60_sma"]) else close
    rsi = float(latest["rsi"]) if pd.notna(latest["rsi"]) else None
    macd = float(latest["macd"]) if pd.notna(latest["macd"]) else None
    macds = float(latest["macds"]) if pd.notna(latest["macds"]) else None
    macdh = float(latest["macdh"]) if pd.notna(latest["macdh"]) else None

    trend_bits = []
    if close < ma20 < ma60:
        trend_bits.append("短中期均线空头排列")
    elif close > ma20 > ma60:
        trend_bits.append("短中期均线多头排列")
    else:
        trend_bits.append("均线结构震荡")
    if rsi is not None:
        if rsi < 30:
            trend_bits.append("RSI处于超卖区")
        elif rsi > 70:
            trend_bits.append("RSI处于超买区")
        else:
            trend_bits.append("RSI处于中性区")
    if macd is not None and macds is not None:
        trend_bits.append("MACD在信号线上方" if macd > macds else "MACD在信号线下方")

    buy_low = min(close, low_20 + 0.25 * atr)
    buy_high = min(ma20, low_20 + 1.2 * atr)
    rebound_trigger = max(ma20, close + 0.8 * atr)
    stop_loss = max(0.01, low_20 - 0.8 * atr)
    take_profit_1 = min(high_20, close + 1.8 * atr)
    take_profit_2 = min(high_60, close + 3.0 * atr)

    return {
        "symbol": symbol.upper(),
        "name": quote.get("name", symbol.upper()),
        "analysis_date": end_date,
        "latest_bar_date": latest_date,
        "data_cutoff": f"{latest_date} close; quote snapshot {quote.get('quote_time') or quote.get('retrieved_at')}",
        "quote": quote,
        "close": close,
        "ma5": float(latest["close_5_sma"]) if pd.notna(latest["close_5_sma"]) else None,
        "ma10": float(latest["close_10_sma"]) if pd.notna(latest["close_10_sma"]) else None,
        "ma20": ma20,
        "ma60": ma60,
        "rsi": rsi,
        "macd": macd,
        "macds": macds,
        "macdh": macdh,
        "atr": atr,
        "low_20": low_20,
        "high_20": high_20,
        "low_60": low_60,
        "high_60": high_60,
        "trend": "；".join(trend_bits),
        "buy_zone": (round(buy_low, 2), round(buy_high, 2)),
        "rebound_trigger": round(rebound_trigger, 2),
        "stop_loss": round(stop_loss, 2),
        "take_profit_zone": (round(take_profit_1, 2), round(take_profit_2, 2)),
    }


def get_stock(
    symbol: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    datetime.strptime(start_date, "%Y-%m-%d")
    datetime.strptime(end_date, "%Y-%m-%d")

    try:
        df = _fetch_daily(symbol, start_date, end_date)
    except Exception as exc:
        return f"Eastmoney stock data unavailable for {symbol}: {exc}"

    output = StringIO()
    df.to_csv(output, index=False, date_format="%Y-%m-%d")
    header = f"# Eastmoney A-share daily data for {symbol.upper()} from {start_date} to {end_date}\n"
    header += f"# Total records: {len(df)}\n"
    header += f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    return header + output.getvalue()


def get_indicator(
    symbol: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    indicator: Annotated[str, "technical indicator to calculate"],
    curr_date: Annotated[str, "current trading date in YYYY-mm-dd format"],
    look_back_days: Annotated[int, "how many calendar days to report"],
) -> str:
    descriptions = {
        "close_50_sma": "50 SMA: medium-term trend and dynamic support/resistance.",
        "close_200_sma": "200 SMA: long-term trend benchmark.",
        "close_10_ema": "10 EMA: short-term responsive trend signal.",
        "macd": "MACD: momentum based on moving-average differences.",
        "macds": "MACD Signal: smoothed MACD signal line.",
        "macdh": "MACD Histogram: gap between MACD and signal.",
        "rsi": "RSI: momentum oscillator for overbought/oversold conditions.",
        "boll": "Bollinger Middle Band: 20-day moving average baseline.",
        "boll_ub": "Bollinger Upper Band: upper volatility band.",
        "boll_lb": "Bollinger Lower Band: lower volatility band.",
        "atr": "ATR: average true range volatility measure.",
        "vwma": "VWMA: volume-weighted moving average.",
        "mfi": "MFI: money flow momentum indicator using price and volume.",
    }
    if indicator not in descriptions:
        raise ValueError(f"Indicator {indicator} is not supported.")

    curr_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    report_start = curr_dt - relativedelta(days=look_back_days)
    fetch_start = curr_dt - relativedelta(days=max(look_back_days + 320, 420))

    try:
        data = _fetch_daily(symbol, fetch_start.strftime("%Y-%m-%d"), curr_date)
        stock_df = data[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        df = wrap(stock_df)
        df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df[indicator]
    except Exception as exc:
        return f"Eastmoney technical indicator data unavailable for {symbol}: {exc}"

    lines = []
    current = curr_dt
    values = dict(zip(df["Date"], df[indicator]))
    while current >= report_start:
        date_key = current.strftime("%Y-%m-%d")
        value = values.get(date_key)
        if value is None or pd.isna(value):
            rendered = "N/A: not a trading day or insufficient history"
        else:
            rendered = str(round(float(value), 4))
        lines.append(f"{date_key}: {rendered}")
        current -= relativedelta(days=1)

    return (
        f"## Eastmoney {indicator} values for {symbol.upper()} "
        f"from {report_start.strftime('%Y-%m-%d')} to {curr_date}\n\n"
        + "\n".join(lines)
        + "\n\n"
        + descriptions[indicator]
    )


def _scaled(value, divisor=100):
    if value in (None, "-", ""):
        return None
    try:
        return float(value) / divisor
    except (TypeError, ValueError):
        return value


def _fmt_value(value) -> str:
    if value in (None, "", "-"):
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(number) >= 100_000_000:
        return f"{number / 100_000_000:.2f}亿元"
    if abs(number) >= 10_000:
        return f"{number / 10_000:.2f}万元"
    return f"{number:.2f}"


def _fmt_ratio(value) -> str:
    if value in (None, "", "-"):
        return "N/A"
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _fetch_financial_rows(
    ticker: str,
    report_name: str,
    curr_date: str | None = None,
    annual_only: bool = False,
    page_size: int = 8,
) -> list[dict]:
    code = _stock_code(ticker)
    params = {
        "sortColumns": "REPORT_DATE",
        "sortTypes": "-1",
        "pageSize": str(page_size),
        "pageNumber": "1",
        "reportName": report_name,
        "columns": "ALL",
        "filter": f'(SECURITY_CODE="{code}")',
    }
    response = _http_get(FINANCIAL_URL, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    rows = ((payload.get("result") or {}).get("data") or [])

    if curr_date:
        cutoff = pd.to_datetime(curr_date)
        filtered = []
        for row in rows:
            notice = pd.to_datetime(row.get("NOTICE_DATE"), errors="coerce")
            report_date = pd.to_datetime(row.get("REPORT_DATE"), errors="coerce")
            effective = notice if not pd.isna(notice) else report_date
            if not pd.isna(effective) and effective <= cutoff + pd.Timedelta(days=1):
                filtered.append(row)
        rows = filtered

    if annual_only:
        rows = [row for row in rows if row.get("DATE_TYPE_CODE") == "001"]

    return rows


def _format_financial_rows(title: str, rows: list[dict], field_map: list[tuple[str, str, str]]) -> str:
    if not rows:
        return f"{title}\n\nNo Eastmoney financial statement rows found."

    parts = [title]
    for row in rows[:6]:
        report_date = str(row.get("REPORT_DATE", ""))[:10]
        notice_date = str(row.get("NOTICE_DATE", ""))[:10]
        heading = f"\n## {report_date}"
        if notice_date:
            heading += f" (notice: {notice_date})"
        parts.append(heading)
        for key, label, kind in field_map:
            value = row.get(key)
            if kind == "ratio":
                rendered = _fmt_ratio(value)
            else:
                rendered = _fmt_value(value)
            parts.append(f"- {label}: {rendered}")
    return "\n".join(parts)


def get_fundamentals(
    ticker: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    curr_date: Annotated[str, "current date, not used"] = None,
) -> str:
    try:
        _, secid = _secid(ticker)
        params = {
            "secid": secid,
            "fields": "f57,f58,f84,f85,f116,f117,f162,f167,f173,f44,f45,f46,f47,f48,f60,f170",
        }
        response = _http_get(QUOTE_URL, params=params, timeout=20)
        response.raise_for_status()
        data = (response.json().get("data") or {})
        if not data:
            return f"No Eastmoney fundamentals snapshot found for {ticker}."

        fields = [
            ("Code", data.get("f57")),
            ("Name", data.get("f58")),
            ("Open", _scaled(data.get("f46"))),
            ("High", _scaled(data.get("f44"))),
            ("Low", _scaled(data.get("f45"))),
            ("Previous Close", _scaled(data.get("f60"))),
            ("Change Percent", _scaled(data.get("f170"))),
            ("Volume", data.get("f47")),
            ("Amount", data.get("f48")),
            ("Total Shares", data.get("f84")),
            ("Float Shares", data.get("f85")),
            ("Total Market Cap", data.get("f116")),
            ("Float Market Cap", data.get("f117")),
            ("Dynamic PE", _scaled(data.get("f162"))),
            ("PB", _scaled(data.get("f167"))),
            ("ROE", data.get("f173")),
        ]
        lines = [f"{label}: {value}" for label, value in fields if value is not None]
        return (
            f"# Eastmoney A-share fundamentals snapshot for {ticker.upper()}\n"
            f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            + "\n".join(lines)
        )
    except Exception as exc:
        return f"Eastmoney fundamentals data unavailable for {ticker}: {exc}"


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    try:
        rows = _fetch_financial_rows(
            ticker,
            "RPT_DMSK_FN_BALANCE",
            curr_date=curr_date,
            annual_only=freq.lower() == "annual",
        )
        fields = [
            ("TOTAL_ASSETS", "总资产", "amount"),
            ("MONETARYFUNDS", "货币资金", "amount"),
            ("ACCOUNTS_RECE", "应收账款", "amount"),
            ("INVENTORY", "存货", "amount"),
            ("FIXED_ASSET", "固定资产", "amount"),
            ("TOTAL_LIABILITIES", "总负债", "amount"),
            ("ACCOUNTS_PAYABLE", "应付账款", "amount"),
            ("TOTAL_EQUITY", "所有者权益", "amount"),
            ("CURRENT_RATIO", "流动比率", "ratio"),
            ("DEBT_ASSET_RATIO", "资产负债率", "ratio"),
        ]
        return _format_financial_rows(
            f"# Eastmoney balance sheet for {ticker.upper()} ({freq})",
            rows,
            fields,
        )
    except Exception as exc:
        return f"Eastmoney balance-sheet data unavailable for {ticker}: {exc}"


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    try:
        rows = _fetch_financial_rows(
            ticker,
            "RPT_DMSK_FN_CASHFLOW",
            curr_date=curr_date,
            annual_only=freq.lower() == "annual",
        )
        fields = [
            ("NETCASH_OPERATE", "经营活动产生的现金流量净额", "amount"),
            ("SALES_SERVICES", "销售商品、提供劳务收到的现金", "amount"),
            ("PAY_STAFF_CASH", "支付给职工以及为职工支付的现金", "amount"),
            ("NETCASH_INVEST", "投资活动产生的现金流量净额", "amount"),
            ("RECEIVE_INVEST_INCOME", "取得投资收益收到的现金", "amount"),
            ("CONSTRUCT_LONG_ASSET", "购建固定资产等支付的现金", "amount"),
            ("NETCASH_FINANCE", "筹资活动产生的现金流量净额", "amount"),
            ("CCE_ADD", "现金及现金等价物净增加额", "amount"),
        ]
        return _format_financial_rows(
            f"# Eastmoney cash-flow statement for {ticker.upper()} ({freq})",
            rows,
            fields,
        )
    except Exception as exc:
        return f"Eastmoney cash-flow data unavailable for {ticker}: {exc}"


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    try:
        rows = _fetch_financial_rows(
            ticker,
            "RPT_DMSK_FN_INCOME",
            curr_date=curr_date,
            annual_only=freq.lower() == "annual",
        )
        fields = [
            ("TOTAL_OPERATE_INCOME", "营业总收入", "amount"),
            ("TOTAL_OPERATE_COST", "营业总成本", "amount"),
            ("OPERATE_COST", "营业成本", "amount"),
            ("SALE_EXPENSE", "销售费用", "amount"),
            ("MANAGE_EXPENSE", "管理费用", "amount"),
            ("FINANCE_EXPENSE", "财务费用", "amount"),
            ("OPERATE_PROFIT", "营业利润", "amount"),
            ("TOTAL_PROFIT", "利润总额", "amount"),
            ("INCOME_TAX", "所得税费用", "amount"),
            ("PARENT_NETPROFIT", "归母净利润", "amount"),
            ("DEDUCT_PARENT_NETPROFIT", "扣非归母净利润", "amount"),
            ("TOI_RATIO", "营收同比", "ratio"),
            ("PARENT_NETPROFIT_RATIO", "归母净利润同比", "ratio"),
        ]
        return _format_financial_rows(
            f"# Eastmoney income statement for {ticker.upper()} ({freq})",
            rows,
            fields,
        )
    except Exception as exc:
        return f"Eastmoney income-statement data unavailable for {ticker}: {exc}"


def get_insider_transactions(ticker: str) -> str:
    return f"Eastmoney insider-transaction data is not implemented for {ticker}."


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _search_news(keyword: str, limit: int = 10) -> list[dict]:
    param = {
        "uid": "",
        "keyword": keyword,
        "type": ["cmsArticleWebOld"],
        "client": "web",
        "clientType": "web",
        "pageIndex": 1,
        "pageSize": limit,
    }
    encoded = urllib.parse.quote(
        json.dumps(param, ensure_ascii=False, separators=(",", ":")),
        safe=":,",
    )
    response = _http_get(f"{SEARCH_URL}?cb=jQuery&param={encoded}", timeout=20)
    response.raise_for_status()
    text = response.text.strip()
    match = re.match(r"^[^(]+\((.*)\)$", text, flags=re.S)
    if not match:
        raise ValueError("Unexpected Eastmoney search response")
    payload = json.loads(match.group(1))
    return (((payload.get("result") or {}).get("cmsArticleWebOld")) or [])


def _format_news(title: str, articles: list[dict], start_date: str | None, end_date: str | None) -> str:
    if not articles:
        return f"{title}\n\nNo Eastmoney news found."

    start_dt = pd.to_datetime(start_date, errors="coerce") if start_date else None
    end_dt = pd.to_datetime(end_date, errors="coerce") if end_date else None
    lines = [title]
    seen = set()
    for article in articles:
        published = pd.to_datetime(article.get("date"), errors="coerce")
        if start_dt is not None and not pd.isna(start_dt) and not pd.isna(published) and published < start_dt:
            continue
        if end_dt is not None and not pd.isna(end_dt) and not pd.isna(published) and published > end_dt + pd.Timedelta(days=1):
            continue
        headline = _strip_html(article.get("title", ""))
        if not headline or headline in seen:
            continue
        seen.add(headline)
        lines.append(f"\n### {headline}")
        if article.get("date"):
            lines.append(f"Date: {article['date']}")
        if article.get("mediaName"):
            lines.append(f"Source: {article['mediaName']}")
        content = _strip_html(article.get("content", ""))
        if content:
            lines.append(content)
        if article.get("url"):
            lines.append(f"Link: {article['url']}")
    if len(lines) == 1:
        return f"{title}\n\nNo Eastmoney news found in the requested date range."
    return "\n".join(lines)


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    try:
        articles = _search_news(_stock_code(ticker), limit=20)
        return _format_news(
            f"## Eastmoney ticker news for {ticker.upper()}, from {start_date} to {end_date}:",
            articles,
            start_date,
            end_date,
        )
    except Exception as exc:
        return f"Eastmoney ticker news unavailable for {ticker}: {exc}"


def get_global_news(curr_date: str = None, lookback_days: int = 7, limit: int = 10) -> str:
    try:
        curr_dt = pd.to_datetime(curr_date or datetime.now().strftime("%Y-%m-%d"))
        start_dt = curr_dt - pd.Timedelta(days=lookback_days or 7)
        keywords = ["A股", "沪深300", "上证指数", "人民币 汇率", "央行 货币政策", "中国 宏观经济"]
        articles = []
        seen = set()
        per_query = max(3, (limit or 10) // 2)
        for keyword in keywords:
            for article in _search_news(keyword, limit=per_query):
                headline = _strip_html(article.get("title", ""))
                if headline and headline not in seen:
                    seen.add(headline)
                    articles.append(article)
                if len(articles) >= (limit or 10):
                    break
            if len(articles) >= (limit or 10):
                break
        return _format_news(
            f"## Eastmoney China macro/A-share news, from {start_dt.strftime('%Y-%m-%d')} to {curr_dt.strftime('%Y-%m-%d')}:",
            articles,
            start_dt.strftime("%Y-%m-%d"),
            curr_dt.strftime("%Y-%m-%d"),
        )
    except Exception as exc:
        return f"Eastmoney global news unavailable: {exc}"


def fetch_guba_posts(ticker: str, limit: int = 30) -> str:
    """Fetch Eastmoney Guba retail discussion posts for A-share sentiment analysis."""
    code = _stock_code(ticker)
    try:
        response = _http_get(f"https://guba.eastmoney.com/list,{code}.html", timeout=20)
        response.raise_for_status()
        selector = Selector(text=response.text)
        posts = []
        for row in selector.css("tr.listitem")[:limit]:
            title = " ".join(row.css("div.title a::text").getall()).strip()
            if not title:
                continue
            href = row.css("div.title a::attr(href)").get() or ""
            if href.startswith("/"):
                href = "https://guba.eastmoney.com" + href
            elif href.startswith("//"):
                href = "https:" + href
            href_code = re.search(r"/news,(\d{6}),", href)
            if href_code and href_code.group(1) != code:
                continue
            posts.append(
                {
                    "title": html.unescape(title),
                    "read": (row.css("div.read::text").get() or "").strip(),
                    "reply": (row.css("div.reply::text").get() or "").strip(),
                    "author": (row.css("div.author a::text").get() or "").strip(),
                    "updated": (row.css("div.update::text").get() or "").strip(),
                    "url": href,
                }
            )

        if not posts:
            return f"Eastmoney Guba returned no posts for {ticker}."

        bullish_words = ("抄底", "买", "看多", "反弹", "低估", "价值", "加仓", "上涨", "机会", "坚定")
        bearish_words = ("跌", "空", "逃", "破", "套", "补跌", "退市", "下跌", "阴跌", "扣钱", "1000")
        bullish = sum(any(word in post["title"] for word in bullish_words) for post in posts)
        bearish = sum(any(word in post["title"] for word in bearish_words) for post in posts)

        lines = [
            f"## Eastmoney Guba retail discussion for {ticker.upper()}",
            f"Posts sampled: {len(posts)}",
            f"Keyword sentiment rough count: bullish={bullish}, bearish={bearish}, neutral/unclear={len(posts) - bullish - bearish}",
            "",
        ]
        for post in posts:
            engagement = []
            if post["read"]:
                engagement.append(f"read {post['read']}")
            if post["reply"]:
                engagement.append(f"reply {post['reply']}")
            suffix = f" ({', '.join(engagement)})" if engagement else ""
            lines.append(f"### {post['title']}{suffix}")
            if post["author"] or post["updated"]:
                lines.append(f"Author: {post['author'] or 'N/A'}; Updated: {post['updated'] or 'N/A'}")
            if post["url"]:
                lines.append(f"Link: {post['url']}")
            lines.append("")
        return "\n".join(lines)
    except Exception as exc:
        return f"Eastmoney Guba discussion unavailable for {ticker}: {exc}"
