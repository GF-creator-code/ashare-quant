"""行情数据客户端网络配置 — 按主机名单绕过系统代理。

问题背景
--------
Windows 系统代理 (通常是 ``127.0.0.1:7890``) 会重置新浪行情连接
(``hq.sinajs.cn`` -> ConnectionReset)，并对东财接口
(``push2.eastmoney.com`` / ``push2his.eastmoney.com``) 间歇性掐断，
导致 akshare 行情接口时通时断、盘中监控拿到过期价。

方案
----
只通过环境变量 ``NO_PROXY`` 将 A 股行情数据主机加入绕过名单：

- 不做任何 ``requests.Session`` monkey-patch，避免全局副作用；
- 不设置 ``NO_PROXY=*``，同一进程内其它外呼 (如 backend 的 LLM 接口)
  仍然走系统代理；
- 设置全局 socket 默认超时 (``SOCKET_TIMEOUT_SECONDS``)：行情接口
  挂起 (长时间无任何数据返回) 时让阻塞调用在有限时间内抛异常，
  上层 try/except 得以落到备选接口，而不是无限挂死；
- ``apply_no_proxy()`` 幂等，重复调用安全，可在任何数据客户端模块
  导入早期调用。
"""

from __future__ import annotations

import os
import socket

# 单次 socket 操作 (connect/recv/send) 超时秒数。只约束"连续 N 秒
# 无数据"，不约束总下载时长，因此不会误杀合法但慢的全市场大包下载
# (如 stock_zh_a_spot)。
SOCKET_TIMEOUT_SECONDS = 30.0

# A 股行情数据主机 (akshare 常用数据源)。域名匹配规则:
# 条目 "eastmoney.com" 同时匹配该域名及其子域 (endswith('.eastmoney.com'))。
MARKET_DATA_HOSTS: tuple[str, ...] = (
    # 东方财富 (日线/实时/盘口/个股信息)
    "eastmoney.com",
    # 新浪财经 (实时快照 hq.sinajs.cn / 日线 finance.sina.com.cn)
    "sinajs.cn",
    "sina.com.cn",
    # 中证指数 (CSI300 成分股)
    "csindex.com.cn",
    # 雪球
    "xueqiu.com",
    # 腾讯行情
    "gtimg.cn",
    "qq.com",
)


def apply_no_proxy() -> None:
    """把行情数据主机并入 ``NO_PROXY`` (幂等, 不清除已有条目)。

    ``requests`` / ``urllib`` 在 Windows 上对 ``no_proxy`` 环境变量是
    惰性读取的，因此在任何时刻调用都会对后续请求生效。
    """
    current = os.environ.get("NO_PROXY", "")
    entries = {entry.strip() for entry in current.split(",") if entry.strip()}
    entries.update(MARKET_DATA_HOSTS)
    merged = ",".join(sorted(entries))
    os.environ["NO_PROXY"] = merged
    os.environ["no_proxy"] = merged
    socket.setdefaulttimeout(SOCKET_TIMEOUT_SECONDS)
