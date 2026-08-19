from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from io import StringIO
import os
from typing import Annotated

from dateutil.relativedelta import relativedelta
import pandas as pd
from stockstats import wrap

from .errors import DataVendorError
from .sina import _format_dataframe, _sina_symbol, _stock_code


@contextmanager
def _no_proxy_env():
    old_upper = os.environ.get("NO_PROXY")
    old_lower = os.environ.get("no_proxy")
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"
    try:
        yield
    finally:
        if old_upper is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = old_upper
        if old_lower is None:
            os.environ.pop("no_proxy", None)
        else:
            os.environ["no_proxy"] = old_lower


def _compact_date(value: str) -> str:
    return datetime.strptime(value, "%Y-%m-%d").strftime("%Y%m%d")


def _fetch_daily(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    import akshare as ak

    code = _stock_code(symbol)
    with _no_proxy_env():
        df = ak.stock_zh_a_hist(
            symbol=code,
            period="daily",
            start_date=_compact_date(start_date),
            end_date=_compact_date(end_date),
            adjust="qfq",
        )
    if df is None or df.empty:
        raise DataVendorError(f"AKShare returned no daily data for {symbol}")
    rename = {
        "日期": "Date",
        "开盘": "Open",
        "收盘": "Close",
        "最高": "High",
        "最低": "Low",
        "成交量": "Volume",
        "成交额": "Amount",
        "振幅": "AmplitudePct",
        "涨跌幅": "ChangePct",
        "涨跌额": "Change",
        "换手率": "TurnoverPct",
    }
    df = df.rename(columns=rename)
    keep = [col for col in rename.values() if col in df.columns]
    df = df[keep].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for column in [col for col in df.columns if col != "Date"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df.dropna(subset=["Date", "Close"])


def get_stock(
    symbol: Annotated[str, "A-share ticker, for example 600519.SH or 000001.SZ"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    try:
        df = _fetch_daily(symbol, start_date, end_date)
    except Exception as exc:
        raise DataVendorError(f"AKShare stock data unavailable for {symbol}: {exc}") from exc
    output = StringIO()
    df.to_csv(output, index=False, date_format="%Y-%m-%d")
    return (
        f"# AKShare A-share daily data for {symbol.upper()} from {start_date} to {end_date}\n"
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
        raise DataVendorError(f"AKShare indicator data unavailable for {symbol}: {exc}") from exc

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
        f"## AKShare {indicator} values for {symbol.upper()} from {report_start.strftime('%Y-%m-%d')} to {curr_date}\n\n"
        + "\n".join(lines)
        + "\n\n"
        + descriptions[indicator]
    )


def get_fundamentals(
    ticker: Annotated[str, "A-share ticker"],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
) -> str:
    import akshare as ak

    code = _stock_code(ticker)
    lines = [f"# AKShare fundamentals for {ticker.upper()} as of {curr_date}"]
    try:
        abstract = ak.stock_financial_abstract(symbol=code)
        lines.append("\n## Financial abstract")
        lines.append(_format_dataframe("", abstract, list(abstract.columns[:7]), limit=18))
    except Exception as exc:
        raise DataVendorError(f"AKShare financial abstract unavailable for {ticker}: {exc}") from exc
    try:
        with _no_proxy_env():
            info = ak.stock_individual_info_em(symbol=code)
        lines.append("\n## Individual info")
        lines.append(_format_dataframe("", info, None, limit=30))
    except Exception as exc:
        lines.append(f"\nIndividual info unavailable: {exc}")
    return "\n".join(lines)


def _financial_report(ticker: str, report_type: str) -> pd.DataFrame:
    import akshare as ak

    try:
        return ak.stock_financial_report_sina(stock=_sina_symbol(ticker), symbol=report_type)
    except Exception as exc:
        raise DataVendorError(f"AKShare {report_type} unavailable for {ticker}: {exc}") from exc


def get_balance_sheet(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    df = _financial_report(ticker, "资产负债表")
    cols = ["报告日", "货币资金", "交易性金融资产", "应收账款", "存货", "流动资产合计", "固定资产净额", "资产总计", "合同负债", "流动负债合计", "负债合计", "所有者权益(或股东权益)合计", "公告日期"]
    return _format_dataframe(f"# AKShare/Sina balance sheet for {ticker.upper()} ({freq})", df, cols)


def get_income_statement(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    df = _financial_report(ticker, "利润表")
    cols = ["报告日", "营业总收入", "营业收入", "营业总成本", "营业成本", "销售费用", "管理费用", "财务费用", "营业利润", "利润总额", "所得税费用", "净利润", "归属于母公司所有者的净利润", "基本每股收益", "公告日期"]
    return _format_dataframe(f"# AKShare/Sina income statement for {ticker.upper()} ({freq})", df, cols)


def get_cashflow(ticker: str, freq: str = "quarterly", curr_date: str = None) -> str:
    df = _financial_report(ticker, "现金流量表")
    cols = ["报告日", "销售商品、提供劳务收到的现金", "经营活动现金流入小计", "经营活动现金流出小计", "经营活动产生的现金流量净额", "投资活动产生的现金流量净额", "筹资活动产生的现金流量净额", "现金及现金等价物净增加额", "期末现金及现金等价物余额", "公告日期"]
    return _format_dataframe(f"# AKShare/Sina cash-flow statement for {ticker.upper()} ({freq})", df, cols)


def get_news(ticker: str, start_date: str, end_date: str) -> str:
    import akshare as ak

    try:
        df = ak.stock_news_em(symbol=_stock_code(ticker))
    except Exception as exc:
        raise DataVendorError(f"AKShare stock news unavailable for {ticker}: {exc}") from exc
    cols = ["新闻标题", "新闻内容", "发布时间", "文章来源", "新闻链接"]
    return _format_dataframe(f"# AKShare/Eastmoney ticker news for {ticker.upper()}, from {start_date} to {end_date}", df, cols, limit=20)


def get_global_news(curr_date: str = None, lookback_days: int = 7, limit: int = 10) -> str:
    import akshare as ak

    try:
        df = ak.stock_info_global_cls(symbol="全部")
    except Exception as exc:
        raise DataVendorError(f"AKShare global news unavailable: {exc}") from exc
    return _format_dataframe(f"# AKShare/CLS global market news as of {curr_date or datetime.now().strftime('%Y-%m-%d')}", df, None, limit=limit or 10)

