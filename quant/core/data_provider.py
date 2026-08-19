"""
Quant Core Data Provider — 统一数据接口
========================================
封装 akshare 数据获取，提供缓存、重试、错误处理。

替代之前分散在 data_engine.py、p1_factor_anchor.py、p5_live_monitor.py、
p2_risk_manager.py 中的重复 akshare 调用逻辑。

设计:
    - DataProvider: 抽象基类，定义数据获取接口
    - AkshareProvider: 基于 akshare 的实现
    - 单例模式，全局共享

用法:
    from quant.core.data_provider import get_provider
    provider = get_provider()
    df = provider.fetch_daily_kline("000001", start="20240101", end="20241231")
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from quant.core.logging import get_logger

logger = get_logger(__name__)

# ═══════════════════════════════════════════════════════════════
#  抽象接口
# ═══════════════════════════════════════════════════════════════


class DataProvider(ABC):
    """数据提供者抽象基类。

    所有数据获取操作必须通过此接口，以便更换数据源时不影响上层逻辑。
    """

    @abstractmethod
    def fetch_daily_kline(
        self, code: str, start_date: str, end_date: str, **kwargs
    ) -> Optional[pd.DataFrame]:
        """获取单只股票日 K 线数据。

        Args:
            code: 股票代码 (如 "000001")
            start_date: 起始日期 "YYYYMMDD"
            end_date: 结束日期 "YYYYMMDD"
            **kwargs: 额外参数 (adjust 等)

        Returns:
            DataFrame with columns: date, open, high, low, close, volume
            如果失败返回 None。
        """
        ...

    @abstractmethod
    def fetch_csi300_constituents(self) -> tuple[list[str], dict[str, str]]:
        """获取沪深 300 成分股列表。

        Returns:
            (codes, names_dict): codes 是股票代码列表，names_dict 是 {code: name}。
        """
        ...

    @abstractmethod
    def fetch_fundamentals(
        self, code: str
    ) -> Optional[dict]:
        """获取单只股票基本面数据。

        Returns:
            dict with keys: pe_ttm, pb, roe, debt_ratio 等。
        """
        ...

    @abstractmethod
    def fetch_capital_flow(
        self, code: str
    ) -> Optional[dict]:
        """获取单只股票资金流向数据。

        Returns:
            dict with keys: main_net, main_ratio, huge_net 等。
        """
        ...

    @abstractmethod
    def fetch_realtime_price(self, code: str) -> Optional[float]:
        """获取实时价格。

        Returns:
            当前价格 (float), 失败返回 None。
        """
        ...


# ═══════════════════════════════════════════════════════════════
#  Akshare 实现
# ═══════════════════════════════════════════════════════════════


class AkshareProvider(DataProvider):
    """基于 akshare 的数据提供者实现。

    特性:
        - 自动重试 (指数退避, 最多 3 次)
        - 交易所前缀自动推断 (sh/sz/bj)
        - 前复权 (qfq) 作为默认复权方式
        - 接口级 fallback (stock_zh_a_daily → stock_zh_a_hist → stock_zh_a_spot)
    """

    MAX_RETRIES = 3
    BASE_DELAY = 0.5  # 基础重试延迟 (秒)

    @staticmethod
    def _infer_prefix(code: str) -> str:
        """推断交易所前缀。

        Rules:
            - 6xxxxx or 5xxxxx → sh (上海)
            - 8xxxxx or 4xxxxx → bj (北京)
            - 其他 → sz (深圳)
        """
        if code.startswith("6") or code.startswith("5"):
            return "sh"
        if code.startswith("8") or code.startswith("4"):
            return "bj"
        return "sz"

    @staticmethod
    def _rename_columns(df: pd.DataFrame) -> pd.DataFrame:
        """标准化列名: 中文 → 英文。"""
        col_map = {
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
            "成交额": "amount", "换手率": "turnover",
        }
        # 同时处理已经是英文的情况
        existing = {c: c for c in df.columns if c not in col_map}
        col_map.update(existing)
        return df.rename(columns=col_map)

    @staticmethod
    def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
        """确保 DataFrame 包含所需的列，并设置正确的类型。"""
        required = ["date", "open", "high", "low", "close", "volume"]
        df = df[[c for c in required if c in df.columns]].copy()
        df["date"] = pd.to_datetime(df["date"])
        for c in ["open", "high", "low", "close", "volume"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    def fetch_daily_kline(
        self,
        code: str,
        start_date: str,
        end_date: str,
        adjust: str = "qfq",
        prefer_intraday: bool = False,
    ) -> Optional[pd.DataFrame]:
        """获取单只股票日 K 线 (支持多接口 fallback)。

        Args:
            code: 股票代码
            start_date: 起始日期 "YYYYMMDD"
            end_date: 结束日期 "YYYYMMDD"
            adjust: 复权方式 "qfq"(前复权) / "hfq"(后复权) / ""(不复权)
            prefer_intraday: 是否优先使用含当日数据的接口 (盘中)

        Returns:
            DataFrame or None
        """
        prefix = self._infer_prefix(code)

        # 接口优先级
        if prefer_intraday:
            # 盘中优先 stock_zh_a_hist (含当日 partial bar)
            apis = [
                ("stock_zh_a_hist", lambda: self._call_hist(code, start_date, end_date, adjust)),
                ("stock_zh_a_daily", lambda: self._call_daily(prefix, code, start_date, end_date, adjust)),
            ]
        else:
            apis = [
                ("stock_zh_a_daily", lambda: self._call_daily(prefix, code, start_date, end_date, adjust)),
                ("stock_zh_a_hist", lambda: self._call_hist(code, start_date, end_date, adjust)),
            ]

        for api_name, api_call in apis:
            result = self._retry_call(api_call, f"{api_name}({code})")
            if result is not None and not result.empty:
                return result

        logger.warning(f"所有接口获取 {code} 数据均失败")
        return None

    def _call_daily(self, prefix: str, code: str, start_date: str,
                    end_date: str, adjust: str) -> Optional[pd.DataFrame]:
        """调用 stock_zh_a_daily 接口。"""
        import akshare as ak
        df = ak.stock_zh_a_daily(
            symbol=f"{prefix}{code}",
            start_date=start_date, end_date=end_date,
            adjust=adjust,
        )
        if df is None or df.empty:
            return None
        df = self._rename_columns(df)
        return self._standardize_columns(df)

    def _call_hist(self, code: str, start_date: str, end_date: str,
                   adjust: str) -> Optional[pd.DataFrame]:
        """调用 stock_zh_a_hist 接口 (含当日 partial)。"""
        import akshare as ak
        df = ak.stock_zh_a_hist(
            symbol=code, period="daily",
            start_date=start_date, end_date=end_date,
            adjust=adjust,
        )
        if df is None or df.empty:
            return None
        df = self._rename_columns(df)
        return self._standardize_columns(df)

    def _retry_call(self, func, label: str) -> Optional[pd.DataFrame]:
        """带指数退避的重试包装器。"""
        import akshare as ak
        for attempt in range(self.MAX_RETRIES):
            try:
                return func()
            except Exception as e:
                delay = self.BASE_DELAY * (attempt + 1)
                if attempt < self.MAX_RETRIES - 1:
                    logger.debug(f"{label} 第{attempt+1}次失败: {e}, {delay}s 后重试")
                    time.sleep(delay)
                else:
                    logger.warning(f"{label} 全部{self.MAX_RETRIES}次尝试均失败: {e}")
        return None

    def fetch_csi300_constituents(self) -> tuple[list[str], dict[str, str]]:
        """获取沪深 300 成分股列表。

        Returns:
            (codes, names_dict)
        """
        import akshare as ak
        try:
            df = ak.index_stock_cons_weight_csindex("000300")
            codes = df["成分券代码"].tolist()
            names = dict(zip(df["成分券代码"], df["成分券名称"]))
            logger.info(f"获取沪深300成分股: {len(codes)} 只")
            return codes, names
        except Exception as e:
            logger.warning(f"获取沪深300成分股失败: {e}, 使用成交量 Top300 替代")
            try:
                spot = ak.stock_zh_a_spot_em()
                spot["成交额"] = pd.to_numeric(spot["成交额"], errors="coerce")
                spot = spot.sort_values("成交额", ascending=False).head(300)
                codes = spot["代码"].tolist()
                names = dict(zip(spot["代码"], spot["名称"]))
                return codes, names
            except Exception as e2:
                logger.error(f"备选方案也失败: {e2}")
                return [], {}

    def fetch_fundamentals(self, code: str) -> Optional[dict]:
        """获取单只股票基本面数据。"""
        import akshare as ak
        try:
            info = ak.stock_financial_analysis_indicator_em(
                symbol=code, indicator="按报告期"
            )
            if info is None or info.empty:
                return None
            latest = info.iloc[-1]
            return {
                "pe_ttm": float(latest.get("市盈率", np.nan) or np.nan),
                "pb": float(latest.get("市净率", np.nan) or np.nan),
                "roe": float(latest.get("净资产收益率", np.nan) or np.nan),
                "debt_ratio": float(latest.get("资产负债率", np.nan) or np.nan),
            }
        except Exception as e:
            logger.warning(f"获取 {code} 基本面失败: {e}")
            return None

    def fetch_capital_flow(self, code: str) -> Optional[dict]:
        """获取单只股票资金流向数据。"""
        import akshare as ak
        try:
            df = ak.stock_individual_fund_flow(stock=code, market="sh" if code.startswith("6") else "sz")
            if df is None or df.empty:
                return None
            latest = df.iloc[-1]
            return {
                "main_net": float(latest.get("主力净流入-净额", 0) or 0),
                "main_ratio": float(latest.get("主力净流入-净占比", 0) or 0),
                "huge_net": float(latest.get("超大单净流入-净额", 0) or 0),
                "big_net": float(latest.get("大单净流入-净额", 0) or 0),
                "medium_net": float(latest.get("中单净流入-净额", 0) or 0),
                "small_net": float(latest.get("小单净流入-净额", 0) or 0),
            }
        except Exception as e:
            logger.warning(f"获取 {code} 资金流向失败: {e}")
            return None

    def fetch_realtime_price(self, code: str) -> Optional[float]:
        """获取实时价格。

        优先级: stock_zh_a_spot → stock_zh_a_daily (昨日收盘)
        """
        import akshare as ak

        # API1: 实时行情
        try:
            spot = ak.stock_zh_a_spot_em()
            row = spot[spot["代码"] == code]
            if len(row) > 0:
                return float(row.iloc[0]["最新价"])
        except Exception:
            pass

        # API2: 最近日线收盘价
        try:
            end = datetime.now().strftime("%Y%m%d")
            start = (datetime.now() - timedelta(days=5)).strftime("%Y%m%d")
            df = self.fetch_daily_kline(code, start, end)
            if df is not None and not df.empty:
                return float(df["close"].iloc[-1])
        except Exception:
            pass

        logger.warning(f"获取 {code} 实时价格失败")
        return None

    def fetch_atr(self, code: str, period: int = 14) -> Optional[float]:
        """计算 ATR (Average True Range)。

        Args:
            code: 股票代码
            period: ATR 周期, 默认 14

        Returns:
            ATR 值, 失败返回 None
        """
        end = datetime.now().strftime("%Y%m%d")
        start = (datetime.now() - timedelta(days=period * 3)).strftime("%Y%m%d")
        df = self.fetch_daily_kline(code, start, end)
        if df is None or len(df) < period:
            return None

        high = df["high"]
        low = df["low"]
        close = df["close"]
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ], axis=1).max(axis=1)
        return float(tr.iloc[-period:].mean())


# ═══════════════════════════════════════════════════════════════
#  单例管理
# ═══════════════════════════════════════════════════════════════

_provider: Optional[DataProvider] = None


def get_provider() -> DataProvider:
    """获取全局数据提供者单例。

    Returns:
        DataProvider 实例 (默认 AkshareProvider)
    """
    global _provider
    if _provider is None:
        _provider = AkshareProvider()
        logger.info("初始化 AkshareProvider")
    return _provider


def set_provider(provider: DataProvider) -> None:
    """设置自定义数据提供者 (测试/回测用)。"""
    global _provider
    _provider = provider
    logger.info(f"切换数据提供者: {provider.__class__.__name__}")
