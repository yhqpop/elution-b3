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

def main():
    print("=" * 50)
    print("  Elution 配置助手")
    print("=" * 50)
    print()
    print("配置 LLM 连接参数后，后续只需运行: python main.py")
    print()

    # 选择 provider
    print("选择 LLM 提供商:")
    print("  1) Ollama（本地模型，默认）")
    print("  2) OpenAI")
    print("  3) OpenRouter")
    print("  4) 其他 OpenAI 兼容 API")
    choice = input("请选择 [1/2/3/4] (默认 1): ").strip() or "1"

    providers = {
        "1": {"name": "ollama", "label": "Ollama"},
        "2": {"name": "openai", "label": "OpenAI"},
        "3": {"name": "openrouter", "label": "OpenRouter"},
        "4": {"name": "ollama", "label": "自定义"},
    }

    provider_info = providers.get(choice, providers["1"])
    provider_name = provider_info["name"]
    provider_label = provider_info["label"]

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

    # model
    default_models = {
        "ollama": "qwen2.5:14b",
        "openai": "gpt-4o",
        "openrouter": "anthropic/claude-sonnet-4",
    }
    default_model = default_models.get(provider_name, "qwen2.5:14b")
    model_hint = f"模型名称 (回车使用默认: {default_model})"
    model = input(f"  {model_hint}: ").strip() or default_model

    # api_key
    api_key = ""
    if provider_name != "ollama":
        api_key = input("  API 密钥: ").strip()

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
  context_length: 131072
  temperature: 0.7
  max_tokens: 4096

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
    print("  现在只需运行:")
    print()
    print(f"    python3 main.py")
    print()
    print("  进入 REPL 后运行 /fullauto 一键开始自我进化")
    print()
    print("  运行 /tune 可随时重新探测模型能力")
    print("=" * 50)


if __name__ == "__main__":
    main()
