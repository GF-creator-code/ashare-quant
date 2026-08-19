"""
Quant Core Calendar — A股交易日历
=================================
统一的交易时间判断、下一个交易日、交易天数计算。

替代之前分散在三处的 is_market_hours() 实现:
    - p7_daily_decision.py:36-42
    - p1_factor_anchor.py:32-38
    - backend/app/config.py:86-93

用法:
    from quant.core.calendar import is_market_hours, MarketCalendar
    if is_market_hours():
        print("盘中交易时段")
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

# ═══════════════════════════════════════════════════════════════
#  A股交易时段定义 (北京时间)
# ═══════════════════════════════════════════════════════════════

MORNING_OPEN = (9, 30)       # 09:30
MORNING_CLOSE = (11, 30)     # 11:30
AFTERNOON_OPEN = (13, 0)     # 13:00
AFTERNOON_CLOSE = (15, 0)    # 15:00


def _time_to_int(hour: int, minute: int) -> int:
    """将 (小时, 分钟) 转为整数 HHMM 格式。"""
    return hour * 100 + minute


def is_market_hours(dt: Optional[datetime] = None) -> bool:
    """判断当前时刻是否在A股交易时段内。

    A股交易时段: 周一至周五 09:30-11:30, 13:00-15:00 (北京时间)

    Args:
        dt: 要检查的时间，默认当前时间。

    Returns:
        True 如果在交易时段内，否则 False。
    """
    if dt is None:
        dt = datetime.now()

    # 周末不交易
    if dt.weekday() >= 5:
        return False

    t = _time_to_int(dt.hour, dt.minute)
    morning = (_time_to_int(*MORNING_OPEN) <= t <= _time_to_int(*MORNING_CLOSE))
    afternoon = (_time_to_int(*AFTERNOON_OPEN) <= t <= _time_to_int(*AFTERNOON_CLOSE))
    return morning or afternoon


def is_trading_day(dt: Optional[datetime] = None) -> bool:
    """判断是否为交易日（周一至周五，不考虑节假日）。

    Args:
        dt: 要检查的日期，默认今天。

    Returns:
        True 如果是交易日（非周末），否则 False。
    """
    if dt is None:
        dt = datetime.now()
    return dt.weekday() < 5


def next_trading_day(dt: Optional[datetime] = None) -> datetime:
    """返回下一个交易日（跳过周末，不考虑节假日）。

    Args:
        dt: 起始日期，默认今天。

    Returns:
        下一个交易日的 datetime (时间部分归零)。
    """
    if dt is None:
        dt = datetime.now()
    next_day = dt.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    while next_day.weekday() >= 5:
        next_day += timedelta(days=1)
    return next_day


def trading_days_between(start: datetime, end: datetime) -> int:
    """计算两个日期之间的交易日数量（粗略，不含节假日）。

    Args:
        start: 起始日期。
        end: 结束日期。

    Returns:
        交易日估算数量。
    """
    if end <= start:
        return 0
    days = (end - start).days
    full_weeks = days // 7
    remaining = days % 7
    count = full_weeks * 5

    current = start.weekday()
    for i in range(remaining):
        if ((current + i) % 7) < 5:
            count += 1

    return count


class MarketCalendar:
    """A股市场日历工具类。

    提供可注入的交易日历，便于测试和回测时模拟不同日期。

    Example:
        cal = MarketCalendar()
        if cal.is_market_hours():
            print("交易中")
        next_day = cal.next_trading_day()
    """

    # 交易时段定义
    MORNING_OPEN = MORNING_OPEN
    MORNING_CLOSE = MORNING_CLOSE
    AFTERNOON_OPEN = AFTERNOON_OPEN
    AFTERNOON_CLOSE = AFTERNOON_CLOSE

    def __init__(self):
        self._holidays: set[str] = set()  # 节假日集合 "2025-01-01"

    def add_holiday(self, date_str: str) -> None:
        """添加节假日 (ISO 格式)。"""
        self._holidays.add(date_str)

    def add_holidays(self, date_strs: list[str]) -> None:
        """批量添加节假日。"""
        self._holidays.update(date_strs)

    def is_holiday(self, dt: Optional[datetime] = None) -> bool:
        """检查是否为节假日。"""
        if dt is None:
            dt = datetime.now()
        return dt.strftime("%Y-%m-%d") in self._holidays

    def is_market_hours(self, dt: Optional[datetime] = None) -> bool:
        """判断是否在交易时段 (含节假日检查)。"""
        if dt is None:
            dt = datetime.now()
        if self.is_holiday(dt):
            return False
        return is_market_hours(dt)

    def is_trading_day(self, dt: Optional[datetime] = None) -> bool:
        """判断是否为交易日 (含节假日检查)。"""
        if dt is None:
            dt = datetime.now()
        if not is_trading_day(dt):
            return False
        return not self.is_holiday(dt)

    def next_trading_day(self, dt: Optional[datetime] = None) -> datetime:
        """返回下一个交易日 (含节假日检查)。"""
        if dt is None:
            dt = datetime.now()
        candidate = next_trading_day(dt)
        while self.is_holiday(candidate):
            candidate = next_trading_day(candidate)
        return candidate


# ═══════════════════════════════════════════════════════════════
#  时段标识辅助
# ═══════════════════════════════════════════════════════════════

def market_session(dt: Optional[datetime] = None) -> str:
    """返回当前市场时段标识。

    Returns:
        'morning' | 'afternoon' | 'lunch_break' | 'closed'
    """
    if dt is None:
        dt = datetime.now()

    if dt.weekday() >= 5:
        return "closed"

    t = _time_to_int(dt.hour, dt.minute)
    morning_start = _time_to_int(*MORNING_OPEN)
    morning_end = _time_to_int(*MORNING_CLOSE)
    afternoon_start = _time_to_int(*AFTERNOON_OPEN)
    afternoon_end = _time_to_int(*AFTERNOON_CLOSE)

    if morning_start <= t <= morning_end:
        return "morning"
    elif afternoon_start <= t <= afternoon_end:
        return "afternoon"
    elif morning_end < t < afternoon_start:
        return "lunch_break"
    else:
        return "closed"


def time_to_market_close(dt: Optional[datetime] = None) -> timedelta:
    """计算距离最近的市场收盘时间。

    Returns:
        timedelta 到收盘的剩余时间。负数表示已收盘。
    """
    if dt is None:
        dt = datetime.now()

    session = market_session(dt)

    if session == "morning":
        close = dt.replace(hour=AFTERNOON_CLOSE[0], minute=AFTERNOON_CLOSE[1],
                           second=0, microsecond=0)
        return close - dt
    elif session == "afternoon":
        close = dt.replace(hour=AFTERNOON_CLOSE[0], minute=AFTERNOON_CLOSE[1],
                           second=0, microsecond=0)
        return close - dt
    elif session == "lunch_break":
        close = dt.replace(hour=AFTERNOON_CLOSE[0], minute=AFTERNOON_CLOSE[1],
                           second=0, microsecond=0)
        return close - dt
    else:
        # 已收盘 -> 返回负的已经过去的时间
        close = dt.replace(hour=AFTERNOON_CLOSE[0], minute=AFTERNOON_CLOSE[1],
                           second=0, microsecond=0)
        if dt > close:
            return close - dt
        # 盘前
        return close - dt
