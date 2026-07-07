"""Elution MemoryManager 示例 — 添加/查询记忆"""
import tempfile
import sys

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.memory.memory_manager import MemoryManager


def main():
    # 使用临时目录避免污染实际项目
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = MemoryManager(memory_dir=tmpdir)

        # 添加项目记忆
        result1 = manager.add_memory("项目使用 Python 3.12 + FastAPI")
        print(f"[添加记忆] {result1}")

        result2 = manager.add_memory("默认数据库是 PostgreSQL 16")
        print(f"[添加记忆] {result2}")

        # 查询记忆
        hits = manager.query_memory("数据库")
        print(f"[查询 '数据库'] 命中 {len(hits)} 条: {hits}")

        hits = manager.query_memory("Python")
        print(f"[查询 'Python'] 命中 {len(hits)} 条: {hits}")


if __name__ == "__main__":
    main()
