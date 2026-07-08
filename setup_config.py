"""Elution 配置助手 — 交互式配置 LLM 连接参数。

用法:
    python setup_config.py
    
然后只需运行:
    python main.py
"""

import os
from pathlib import Path

CONFIG_DIR = Path.home() / ".elution"
CONFIG_PATH = CONFIG_DIR / "config.yaml"

# 各 provider 的推荐模型列表（最后一项始终是"自定义"）
PROVIDER_MODELS = {
    "ollama": [
        ("qwen3.6-27b",     "Qwen3.6-27B (推荐, 128K 上下文)"),
        ("qwen3-235b",      "Qwen3-235B-A22B (MoE, 128K)"),
        ("qwen3-30b",       "Qwen3-30B (128K)"),
        ("qwen3-14b",       "Qwen3-14B (128K)"),
        ("qwen2.5-14b",     "Qwen2.5-14B (稳定版)"),
        ("qwen2.5-7b",      "Qwen2.5-7B (轻量)"),
        ("llama3.1-70b",    "Llama 3.1-70B"),
        ("llama3.1-8b",     "Llama 3.1-8B"),
        ("deepseek-r1-70b", "DeepSeek-R1-70B"),
        ("deepseek-r1-32b", "DeepSeek-R1-32B"),
        ("deepseek-r1-14b", "DeepSeek-R1-14B"),
        ("mistral-7b",      "Mistral-7B"),
    ],
    "openai": [
        ("gpt-4o",              "GPT-4o (推荐)"),
        ("gpt-4o-mini",         "GPT-4o-mini (高速)"),
        ("gpt-4-turbo",         "GPT-4 Turbo"),
        ("gpt-3.5-turbo",       "GPT-3.5 Turbo"),
        ("o1-preview",          "o1-preview"),
        ("o1-mini",             "o1-mini"),
    ],
    "openrouter": [
        ("anthropic/claude-sonnet-4",       "Claude Sonnet 4 (推荐)"),
        ("anthropic/claude-3.5-sonnet",     "Claude 3.5 Sonnet"),
        ("anthropic/claude-3-opus",         "Claude 3 Opus"),
        ("google/gemini-2.0-flash-001",     "Gemini 2.0 Flash"),
        ("google/gemini-2.0-pro-001",       "Gemini 2.0 Pro"),
        ("deepseek/deepseek-r1",            "DeepSeek R1"),
        ("qwen/qwen-2.5-72b-instruct",      "Qwen 2.5 72B"),
    ],
    "其他": [
        ("qwen3.6-27b",     "Qwen3.6-27B (推荐本地)"),
        ("qwen3-235b",      "Qwen3-235B-A22B"),
        ("llama3.1-8b",     "Llama 3.1-8B"),
        ("deepseek-r1-14b", "DeepSeek-R1-14B"),
    ],
}


def select_model(provider_name: str, provider_label: str) -> str:
    """显示模型选择列表，返回选中的模型名。"""
    models = PROVIDER_MODELS.get(provider_name, PROVIDER_MODELS.get("其他", []))
    
    print(f"\n选择 {provider_label} 模型:")
    for i, (name, desc) in enumerate(models, 1):
        print(f"  {i:2d}) {desc}")
    print(f"  {len(models)+1:2d}) 自定义（手动输入模型名称）")
    
    choice = input(f"\n请选择 [1-{len(models)+1}] (默认 1): ").strip()
    
    if choice == "" or not choice.isdigit():
        return models[0][0]
    
    idx = int(choice)
    if 1 <= idx <= len(models):
        return models[idx - 1][0]
    
    # 自定义
    custom = input("  输入模型名称: ").strip()
    return custom or models[0][0]


def main():
    print("=" * 50)
    print("  Elution 配置助手")
    print("=" * 50)
    print()
    print("配置 LLM 连接参数后，后续只需运行: python main.py")
    print()

    # 选择 provider
    print("选择 LLM 提供商:")
    print("  1) Ollama（本地模型，推荐）")
    print("  2) OpenAI")
    print("  3) OpenRouter")
    print("  4) 其他 OpenAI 兼容 API（自定义本地模型）")
    choice = input("请选择 [1/2/3/4] (默认 1): ").strip() or "1"

    provider_map = {
        "1": ("ollama", "Ollama"),
        "2": ("openai", "OpenAI"),
        "3": ("openrouter", "OpenRouter"),
        "4": ("ollama", "自定义"),
    }
    provider_name, provider_label = provider_map.get(choice, provider_map["1"])

    print(f"\n--- {provider_label} 配置 ---")

    # base_url
    default_urls = {
        "ollama": "http://localhost:11434/v1",
        "openai": "https://api.openai.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
    }
    default_url = default_urls.get(provider_name, "http://localhost:11434/v1")
    url_hint = f"API 地址 (回车使用默认: {default_url})"
    base_url = input(f"  {url_hint}: ").strip() or default_url

    # 模型选择
    model = select_model(provider_name, provider_label)

    # api_key
    api_key = ""
    if provider_name != "ollama" or choice == "4":
        api_key = input("  API 密钥 (无则回车跳过): ").strip()

    # 生成配置
    config = f"""# Elution 配置文件
# 由 setup_config.py 自动生成
# 编辑此文件可修改 LLM 连接参数

default_provider: "{provider_name}"

providers:
  {provider_name}:
    api_key: "{api_key}"
    base_url: "{base_url}"
    model: "{model}"

agent:
  max_turns: 5
  context_length: {131072 if 'qwen3' in model.lower() or '128k' in base_url.lower() or '131072' in base_url else 131072}
  temperature: 0.7
  max_tokens: 16384

compression:
  enabled: true
  threshold: 0.85
"""

    # 写入
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(config, encoding="utf-8")

    print()
    print("=" * 50)
    print("  配置已保存到:", CONFIG_PATH)
    print()
    print(f"  提供商: {provider_label}")
    print(f"  模型:   {model}")
    print()
    print("  现在只需运行:")
    print()
    print(f"    python3 main.py")
    print()
    print("  进入 REPL 后运行 /fullauto 一键开始自我进化")
    print("=" * 50)


if __name__ == "__main__":
    main()
