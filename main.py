"""Elution 项目入口点。

调用 src.cli.main() 启动 CLI 交互界面。

用法:
    python main.py --interactive --mock
    python main.py --prompt "你好" --mock
    python main.py --config config.yaml --model gpt-4
"""

from src.cli import main

if __name__ == "__main__":
    main()
