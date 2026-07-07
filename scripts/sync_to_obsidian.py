#!/usr/bin/env python3
"""
Elution ↔ Obsidian 强制双同步脚本

用法:
  python3 scripts/sync_to_obsidian.py          # 全量同步
  python3 scripts/sync_to_obsidian.py --check  # 仅校验一致性

设计规范:
  1. notes/ 和 progress/ 各自独立同步
  2. 零混叠: notes 文件不会进入 progress，反之亦然
  3. 双向校验: 代码库和 Obsidian 必须完全一致
  4. 自动清理: Obsidian 中存在但代码库中不存在的残留文件会被删除
"""

import sys
from pathlib import Path

ELUTION = Path("/mnt/c/Users/t/Desktop/elution")
OBSIDIAN = Path("/mnt/c/Users/t/Documents/Obsidian Vault/Elution")


def sync_dir(src_dir: Path, dst_dir: Path, label: str) -> list:
    """同步单个目录，返回差异列表。"""
    diffs = []
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # src → dst: 复制/更新
    src_files = {f.name: f for f in src_dir.iterdir() if f.is_file()}
    dst_files = {f.name: f for f in dst_dir.iterdir() if f.is_file()}

    for name, src_path in src_files.items():
        dst_path = dst_dir / name
        if dst_path.exists():
            # 快速比对
            if src_path.stat().st_mtime > dst_path.stat().st_mtime:
                src_path.read_bytes()  # 触发读取
                dst_path.write_bytes(src_path.read_bytes())
                diffs.append(f"  {label} 更新: {name}")
        else:
            src_path.read_bytes()
            dst_path.write_bytes(src_path.read_bytes())
            diffs.append(f"  {label} 新增: {name}")

    # dst 中有但 src 中没有的 → 清理残留
    for name, dst_path in dst_files.items():
        if name not in src_files:
            if "--check" not in sys.argv:
                dst_path.unlink()
                diffs.append(f"  {label} 清理残留: {name}")
            else:
                diffs.append(f"  {label} 残留待清理: {name}")

    return diffs


def main():
    check_only = "--check" in sys.argv

    if check_only:
        print("=== 校验模式 ===")
    else:
        print("=== 强制双同步 ===")

    all_diffs = []

    # notes/
    all_diffs.extend(sync_dir(
        ELUTION / "notes",
        OBSIDIAN / "notes",
        "notes",
    ))

    # progress/
    all_diffs.extend(sync_dir(
        ELUTION / "progress",
        OBSIDIAN / "progress",
        "progress",
    ))

    # PROJECT_OVERVIEW.md
    overview_src = ELUTION / "PROJECT_OVERVIEW.md"
    overview_dst = OBSIDIAN / "PROJECT_OVERVIEW.md"
    if overview_src.exists():
        overview_dst.write_bytes(overview_src.read_bytes())
        all_diffs.append("  总览同步: PROJECT_OVERVIEW.md")

    if all_diffs:
        for d in all_diffs:
            print(d)
    else:
        print("  双目录已完全同步，无差异")

    # 最终校验
    notes_src = set(f.name for f in (ELUTION / "notes").iterdir() if f.is_file())
    notes_dst = set(f.name for f in (OBSIDIAN / "notes").iterdir() if f.is_file())
    prog_src = set(f.name for f in (ELUTION / "progress").iterdir() if f.is_file())
    prog_dst = set(f.name for f in (OBSIDIAN / "progress").iterdir() if f.is_file())

    ok = True
    if notes_src != notes_dst:
        print(f"  [!] notes 不一致: 代码库 {len(notes_src)} vs Obsidian {len(notes_dst)}")
        ok = False
    if prog_src != prog_dst:
        print(f"  [!] progress 不一致: 代码库 {len(prog_src)} vs Obsidian {len(prog_dst)}")
        ok = False

    if ok:
        print(f"  ✓ 校验通过: notes={len(notes_src)}篇, progress={len(prog_src)}篇")
    else:
        print("  ✗ 校验失败，请检查")
        sys.exit(1)


if __name__ == "__main__":
    main()
