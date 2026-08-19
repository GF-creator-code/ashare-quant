"""
llm_config.py — Multi-LLM Provider Configuration
================================================
为量化交易系统提供统一的 LLM 提供商配置。

支持的提供商: DeepSeek, OpenAI, Anthropic, Google Gemini, xAI Grok,
              通义千问 Qwen, 智谱 GLM, MiniMax, OpenRouter, Ollama, Azure OpenAI

用法:
    from llm_config import get_llm_config
    llm = get_llm_config()
    print(llm.provider)          # 'deepseek'
    print(llm.deep_think_llm)    # 'deepseek-v4-pro'
    price_in, price_out = llm.get_pricing("deep_think")

配置方式 (优先级从高到低):
    1. 环境变量 LLM_PROVIDER 选择提供商
    2. 环境变量 TRADINGAGENTS_DEEP_THINK_LLM / QUICK_THINK_LLM 覆盖模型名
    3. 提供商注册表默认值
"""

import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

# ═══════════════════════════════════════════════════════════════
#  提供商注册表
#  每项: deep_think 模型 / quick_think 模型 / 价格(输入,输出)每1M tokens USD / 后端URL / API密钥环境变量
# ═══════════════════════════════════════════════════════════════

PROVIDER_REGISTRY: Dict[str, Dict] = {
    "deepseek": {
        "name": "DeepSeek",
        "deep_think":  {"model": "deepseek-v4-pro",   "price_input": 0.14,  "price_output": 0.28},
        "quick_think": {"model": "deepseek-v4-flash",  "price_input": 0.07,  "price_output": 0.14},
        "backend_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "name": "OpenAI",
        "deep_think":  {"model": "o1",                 "price_input": 2.50,  "price_output": 10.00},
        "quick_think": {"model": "gpt-4o",              "price_input": 0.15,  "price_output": 0.60},
        "backend_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    },
    "anthropic": {
        "name": "Anthropic Claude",
        "deep_think":  {"model": "claude-opus-4-20250514", "price_input": 3.00, "price_output": 15.00},
        "quick_think": {"model": "claude-sonnet-4-20250514", "price_input": 3.00, "price_output": 15.00},
        "backend_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "google": {
        "name": "Google Gemini",
        "deep_think":  {"model": "gemini-2.5-pro",     "price_input": 1.25,  "price_output": 5.00},
        "quick_think": {"model": "gemini-2.5-flash",   "price_input": 0.15,  "price_output": 0.60},
        "backend_url": "https://generativelanguage.googleapis.com/v1beta",
        "api_key_env": "GOOGLE_API_KEY",
    },
    "xai": {
        "name": "xAI Grok",
        "deep_think":  {"model": "grok-3",             "price_input": 0.50,  "price_output": 1.50},
        "quick_think": {"model": "grok-3-mini",        "price_input": 0.15,  "price_output": 0.50},
        "backend_url": "https://api.x.ai/v1",
        "api_key_env": "XAI_API_KEY",
    },
    "qwen": {
        "name": "通义千问 Qwen",
        "deep_think":  {"model": "qwen-max",           "price_input": 0.20,  "price_output": 0.60},
        "quick_think": {"model": "qwen-plus",          "price_input": 0.08,  "price_output": 0.24},
        "backend_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "glm": {
        "name": "智谱 GLM",
        "deep_think":  {"model": "glm-6",              "price_input": 0.15,  "price_output": 0.50},
        "quick_think": {"model": "glm-6-flash",        "price_input": 0.08,  "price_output": 0.20},
        "backend_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key_env": "ZHIPU_API_KEY",
    },
    "minimax": {
        "name": "MiniMax",
        "deep_think":  {"model": "minimax-text-01",    "price_input": 0.15,  "price_output": 0.50},
        "quick_think": {"model": "minimax-fast",       "price_input": 0.08,  "price_output": 0.20},
        "backend_url": "https://api.minimax.chat/v1",
        "api_key_env": "MINIMAX_API_KEY",
    },
    "openrouter": {
        "name": "OpenRouter",
        "deep_think":  {"model": "openrouter/auto",    "price_input": 0.50,  "price_output": 1.50},
        "quick_think": {"model": "openrouter/auto",    "price_input": 0.15,  "price_output": 0.50},
        "backend_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "ollama": {
        "name": "Ollama (本地)",
        "deep_think":  {"model": "llama3.1:70b",       "price_input": 0.00,  "price_output": 0.00},
        "quick_think": {"model": "llama3.1:8b",        "price_input": 0.00,  "price_output": 0.00},
        "backend_url": "http://localhost:11434/v1",
        "api_key_env": "",  # 本地部署不需要 API key
    },
    "azure": {
        "name": "Azure OpenAI",
        "deep_think":  {"model": "",                    "price_input": 2.50,  "price_output": 10.00},
        "quick_think": {"model": "",                    "price_input": 0.15,  "price_output": 0.60},
        "backend_url": "",  # 使用 AZURE_OPENAI_ENDPOINT 环境变量
        "api_key_env": "AZURE_OPENAI_API_KEY",
    },
}


@dataclass
class LLMConfig:
    """运行时 LLM 配置 — 从环境变量加载。

    通过 LLM_PROVIDER 选择提供商，自动解析对应的模型名、后端 URL 和定价。
    """

    provider: str = "deepseek"
    provider_name: str = "DeepSeek"
    deep_think_llm: str = "deepseek-v4-pro"
    quick_think_llm: str = "deepseek-v4-flash"
    backend_url: str = "https://api.deepseek.com"
    output_language: str = "Chinese"
    api_key_env: str = "DEEPSEEK_API_KEY"

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """从环境变量加载配置。

        llm_config 以提供商注册表为权威来源。TRADINGAGENTS_* 环境变量
        由 TradingAgents 框架直接读取 (通过其 config.loader), llm_config 不解析它们。
        用户只需设置 LLM_PROVIDER 来切换提供商。
        """
        provider = os.environ.get("LLM_PROVIDER", "deepseek").strip().lower()

        # 获取提供商默认值, 未知提供商回退到 deepseek
        provider_cfg = PROVIDER_REGISTRY.get(provider, PROVIDER_REGISTRY["deepseek"])

        return cls(
            provider=provider,
            provider_name=provider_cfg["name"],
            deep_think_llm=provider_cfg["deep_think"]["model"],
            quick_think_llm=provider_cfg["quick_think"]["model"],
            backend_url=provider_cfg["backend_url"],
            output_language="Chinese",
            api_key_env=provider_cfg["api_key_env"],
        )

    def get_pricing(self, model_type: str = "deep_think") -> Tuple[float, float]:
        """返回 (输入价格, 输出价格) 每百万 tokens (USD)。"""
        provider_cfg = PROVIDER_REGISTRY.get(self.provider, PROVIDER_REGISTRY["deepseek"])
        pricing = provider_cfg.get(model_type, provider_cfg["deep_think"])
        return (pricing["price_input"], pricing["price_output"])

    def get_tradingagents_env(self) -> Dict[str, str]:
        """生成 TradingAgents 所需的环境变量字典。"""
        env = {
            "TRADINGAGENTS_LLM_PROVIDER": self.provider,
            "TRADINGAGENTS_DEEP_THINK_LLM": self.deep_think_llm,
            "TRADINGAGENTS_QUICK_THINK_LLM": self.quick_think_llm,
            "TRADINGAGENTS_LLM_BACKEND_URL": self.backend_url,
            "TRADINGAGENTS_OUTPUT_LANGUAGE": self.output_language,
        }
        return env

    def apply_to_env(self) -> None:
        """将 TradingAgents 环境变量写入 os.environ (不覆盖已有值)。"""
        for key, value in self.get_tradingagents_env().items():
            os.environ.setdefault(key, value)

    def __repr__(self) -> str:
        return (f"LLMConfig(provider={self.provider!r}, "
                f"deep={self.deep_think_llm!r}, quick={self.quick_think_llm!r})")


# ═══════════════════════════════════════════════════════════════
#  辅助函数
# ═══════════════════════════════════════════════════════════════

def _auto_load_dotenv() -> None:
    """尝试加载 .env 文件 (如果 python-dotenv 可用)。"""
    try:
        from dotenv import load_dotenv

        # 搜索路径: 项目根目录 → 父目录 → TradingAgents-main/
        script_dir = os.path.dirname(os.path.abspath(__file__))
        for candidate in [
            os.path.join(script_dir, ".env"),
            os.path.join(os.path.dirname(script_dir), ".env"),
            os.path.join(script_dir, "TradingAgents-main", ".env"),
        ]:
            if os.path.exists(candidate):
                load_dotenv(candidate)
                return
    except ImportError:
        pass


# Module 加载时自动导入 .env 文件 (API keys)
_auto_load_dotenv()

# Module-level 缓存 (首次调用时加载)
_llm_config: Optional[LLMConfig] = None


def get_llm_config() -> LLMConfig:
    """获取全局 LLM 配置 (缓存, 首次调用时从环境变量加载)。

    以提供商注册表为权威来源, 不受 TradingAgents .env 中的模型名影响。
    用户只需设置 LLM_PROVIDER 环境变量来选择提供商。
    """
    global _llm_config
    if _llm_config is None:
        _llm_config = LLMConfig.from_env()
        _llm_config.apply_to_env()  # 写入 TradingAgents 兼容的环境变量
    return _llm_config


def reset_llm_config() -> None:
    """强制重新加载配置 (切换提供商后调用)。"""
    global _llm_config
    _llm_config = None


# ═══════════════════════════════════════════════════════════════
#  提供商列表 (供 CLI 显示)
# ═══════════════════════════════════════════════════════════════

def list_providers() -> Dict[str, str]:
    """返回 {provider_key: display_name} 映射。"""
    return {k: v["name"] for k, v in PROVIDER_REGISTRY.items()}
