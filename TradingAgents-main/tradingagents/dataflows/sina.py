from __future__ import annotations

from datetime import datetime
from io import StringIO
import json
import re
from typing import Annotated

from bs4 import BeautifulSoup
from dateutil.relativedelta import relativedelta
import pandas as pd
import requests
from stockstats import wrap

from .errors import DataVendorError


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Referer": "https://finance.sina.com.cn/",
}


def _http_get(url: str, *, params: dict | None = None, timeout: int = 20, encoding: str | None = None):
    session = requests.Session()
    session.trust_env = False
    response = session.get(url, params=params, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    if encoding:
        response.encoding = encoding
    return response


def _stock_code(symbol: str) -> str:
    raw = symbol.strip().upper()
    if raw.startswith(("SH", "SZ", "BJ")):
        raw = raw[2:]
    if "." in raw:
        raw = raw.split(".", 1)[0]
    if not raw.isdigit() or len(raw) != 6:
        raise DataVendorError(f"Sina only supports 6-digit A-share symbols, got {symbol}")
    return raw


def _sina_symbol(symbol: str) -> str:
    raw = symbol.strip().upper()
    if "." in raw:
        code, suffix = raw.split(".", 1)
        prefix = {"SH": "sh", "SZ": "sz", "BJ": "bj"}.get(suffix)
        if prefix:
            return prefix + code
    code = _stock_code(raw)
    if code.startswith(("6", "9")):
        return "sh" + code
    if code.startswith(("8", "4")):
        return "bj" + code
    return "sz" + code


def _fetch_daily(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    datalen = max((end_dt - start_dt).days + 90, 120)
    params = {
        "symbol": _sina_symbol(symbol),
        "scale": "240",
        "ma": "no",
        "datalen": str(datalen),
    }
    response = _http_get(
        "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20_K=/CN_MarketDataService.getKLineData",
        params=params,
        timeout=20,
    )
    match = re.search(r"var\s+_K\s*=\s*\(?\s*(\[.*?\])\s*\)?\s*;?", response.text, flags=re.S)
    if not match:
        raise DataVendorError("Unexpected Sina K-line response")
    rows = json.loads(match.group(1))
    if not rows:
        raise DataVendorError(f"Sina returned no K-line data for {symbol}")
    df = pd.DataFrame(rows).rename(
        columns={
            "day": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for column in ["Open", "High", "Low", "Close", "Volume"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df[(df["Date"] >= pd.Timestamp(start_dt)) & (df["Date"] <= pd.Timestamp(end_dt))]
    return df.dropna(subset=["Date", "Close"])


def get_stock(
    symbol: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    try:
        df = _fetch_daily(symbol, start_date, end_date)
    except Exception as exc:
        raise DataVendorError(f"Sina stock data unavailable for {symbol}: {exc}") from exc
    output = StringIO()
    df.to_csv(output, index=False, date_format="%Y-%m-%d")
    return (
        f"# Sina A-share daily data for {symbol.upper()} from {start_date} to {end_date}\n"
        f"# Total records: {len(df)}\n"
        f"# Data retrieved on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        + output.getvalue()
    )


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
        raise DataVendorError(f"Sina indicator data unavailable for {symbol}: {exc}") from exc

    lines = []
    current = curr_dt
    values = dict(zip(df["Date"], df[indicator]))
    while current >= report_start:
        key = current.strftime("%Y-%m-%d")
        value = values.get(key)
        rendered = "N/A: not a trading day or insufficient history" if value is None or pd.isna(value) else str(round(float(value), 4))
        lines.append(f"{key}: {rendered}")
        current -= relativedelta(days=1)
    return (
        f"## Sina {indicator} values for {symbol.upper()} from {report_start.strftime('%Y-%m-%d')} to {curr_date}\n\n"
        + "\n".join(lines)
        + "\n\n"
        + descriptions[indicator]
    )


def get_quote_snapshot(symbol: str) -> dict:
    response = _http_get(f"https://hq.sinajs.cn/list={_sina_symbol(symbol)}", timeout=20, encoding="GB18030")
    match = re.search(r'="(.*)"', response.text)
    if not match:
        raise DataVendorError("Unexpected Sina quote response")
    parts = match.group(1).split(",")
    if len(parts) < 32 or not parts[0]:
        raise DataVendorError(f"Sina returned no quote for {symbol}")
    return {
        "code": _stock_code(symbol),
        "name": parts[0],
        "open": _to_float(parts[1]),
        "previous_close": _to_float(parts[2]),
        "last": _to_float(parts[3]),
        "high": _to_float(parts[4]),
        "low": _to_float(parts[5]),
        "volume": _to_float(parts[8]),
        "amount": _to_float(parts[9]),
        "quote_time": f"{parts[30]} {parts[31]}",
        "retrieved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _to_float(value: str):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_dataframe(title: str, df: pd.DataFrame, columns: list[str] | None = None, limit: int = 8) -> str:
    if df is None or df.empty:
        raise DataVendorError(f"{title} returned no rows")
    view = df.copy()
    if columns:
        selected = [col for col in columns if col in view.columns]
        if selected:
            view = view[selected]
    view = view.head(limit)
    output = StringIO()
    view.to_csv(output, index=False)
    return f"{title}\n\n{output.getvalue()}"


def _financial_report(ticker: str, report_type: str) -> pd.DataFrame:
    import akshare as ak

    try:
        return ak.stock_financial_report_sina(stock=_sina_symbol(ticker), symbol=report_type)
    except Exception as exc:
        raise DataVendorError(f"Sina {report_type} unavailable for {ticker}: {exc}") from exc


def get_fundamentals(
    ticker: Annotated[str, "A-share ticker"],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
) -> str:
    import akshare as ak

    code = _stock_code(ticker)
    lines = [f"# Sina fundamentals for {ticker.upper()} as of {curr_date}"]
    try:
        quote = get_quote_snapshot(ticker)
        lines.append("\n## Quote snapshot")
        for key, value in quote.items():
            lines.append(f"- {key}: {value}")
    except Exception as exc:
        lines.append(f"\nQuote snapshot unavailable: {exc}")
    try:
        abstract = ak.stock_financial_abstract(symbol=code)
        latest_cols = list(abstract.columns[:7])
        lines.append("\n## Sina financial abstract")
        lines.append(_format_dataframe("", abstract, latest_cols, limit=18))
    except Exception as exc:
        lines.append(f"\nFinancial abstract unavailable: {exc}")
    return "\n".join(lines)


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    df = _financial_report(ticker, "资产负债表")
    cols = ["报告日", "货币资金", "交易性金融资产", "应收账款", "存货", "流动资产合计", "固定资产净额", "资产总计", "合同负债", "流动负债合计", "负债合计", "所有者权益(或股东权益)合计", "公告日期"]
    return _format_dataframe(f"# Sina balance sheet for {ticker.upper()} ({freq})", df, cols)


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    df = _financial_report(ticker, "利润表")
    cols = ["报告日", "营业总收入", "营业收入", "营业总成本", "营业成本", "销售费用", "管理费用", "财务费用", "营业利润", "利润总额", "所得税费用", "净利润", "归属于母公司所有者的净利润", "基本每股收益", "公告日期"]
    return _format_dataframe(f"# Sina income statement for {ticker.upper()} ({freq})", df, cols)


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    df = _financial_report(ticker, "现金流量表")
    cols = ["报告日", "销售商品、提供劳务收到的现金", "经营活动现金流入小计", "经营活动现金流出小计", "经营活动产生的现金流量净额", "投资活动产生的现金流量净额", "筹资活动产生的现金流量净额", "现金及现金等价物净增加额", "期末现金及现金等价物余额", "公告日期"]
    return _format_dataframe(f"# Sina cash-flow statement for {ticker.upper()} ({freq})", df, cols)


def _extract_links(html: str, base_title: str, limit: int) -> str:
    soup = BeautifulSoup(html, "html.parser")
    lines = [base_title]
    seen = set()
    for anchor in soup.find_all("a", href=True):
        title = anchor.get_text(" ", strip=True)
        href = anchor["href"].strip()
        if len(title) < 8 or title in seen:
            continue
        if not href.startswith(("http://", "https://")):
            continue
        seen.add(title)
        lines.append(f"\n### {title}")
        lines.append(f"Link: {href}")
        if len(seen) >= limit:
            break
    if len(lines) == 1:
        raise DataVendorError("Sina returned no parseable news links")
    return "\n".join(lines)


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    response = _http_get(
        f"https://vip.stock.finance.sina.com.cn/corp/go.php/vCB_AllNewsStock/symbol/{_sina_symbol(ticker)}.phtml",
        timeout=20,
        encoding="gb2312",
    )
    return _extract_links(
        response.text,
        f"## Sina ticker news links for {ticker.upper()}, from {start_date} to {end_date}",
        20,
    )


def get_global_news(curr_date: str = None, lookback_days: int = 7, limit: int = 10) -> str:
    response = _http_get("https://finance.sina.com.cn/", timeout=20, encoding="utf-8")
    return _extract_links(
        response.text,
        f"## Sina finance front-page news links as of {curr_date or datetime.now().strftime('%Y-%m-%d')}",
        limit or 10,
    )
