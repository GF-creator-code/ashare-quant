"""
代理配置兼容入口 (旧模块名保留)。

历史版本通过 monkey-patch ``requests.Session`` 全局禁用系统代理，
副作用会影响同一进程内其它需要代理的外呼。当前实现仅调用
:func:`quant.data.network.apply_no_proxy` —— 按行情数据主机名单
配置 ``NO_PROXY`` 环境变量，无任何全局补丁。

供 backend 主入口 / 旧脚本 / 测试保持 import 兼容，新代码应直接
导入 :mod:`quant.data.network`。
"""

from quant.data.network import MARKET_DATA_HOSTS, apply_no_proxy

apply_no_proxy()

__all__ = ["apply_no_proxy", "MARKET_DATA_HOSTS"]
