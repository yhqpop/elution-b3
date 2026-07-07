#!/bin/bash
# Obsidian 双向同步脚本
# 用法: ./scripts/sync_obsidian.sh [push|pull|sync]
#   push  - project -> Obsidian (默认)
#   pull  - Obsidian -> project
#   sync  - 双向合并 (新文件两边都复制，冲突时 Obsidian 优先)

PROJECT="/mnt/c/Users/t/Desktop/elution"
OBSIDIAN="/mnt/c/Users/t/Documents/Obsidian Vault/Elution"

NOTES_SRC="$PROJECT/notes"
NOTES_DST="$OBSIDIAN/Notes"
PROGRESS_SRC="$PROJECT/progress"
PROGRESS_DST="$OBSIDIAN/Progress"

sync_dir() {
    local src=$1 dst=$2 direction=$3 label=$4
    if [ "$direction" = "push" ] || [ "$direction" = "sync" ]; then
        for f in "$src"/*; do
            [ -f "$f" ] || continue
            bn=$(basename "$f")
            if [ ! -f "$dst/$bn" ] || [ "$direction" = "push" ]; then
                cp "$f" "$dst/$bn"
                echo "  [push] $label/$bn -> Obsidian"
            fi
        done
    fi
    if [ "$direction" = "pull" ] || [ "$direction" = "sync" ]; then
        for f in "$dst"/*; do
            [ -f "$f" ] || continue
            bn=$(basename "$f")
            if [ ! -f "$src/$bn" ]; then
                cp "$f" "$src/$bn"
                echo "  [pull] $label/$bn <- Obsidian"
            elif [ "$direction" = "pull" ]; then
                cp "$f" "$src/$bn"
                echo "  [pull] $label/$bn <- Obsidian (overwrite)"
            fi
        done
    fi
}

case "${1:-push}" in
    push)
        sync_dir "$NOTES_SRC" "$NOTES_DST" push "notes"
        sync_dir "$PROGRESS_SRC" "$PROGRESS_DST" push "progress"
        ;;
    pull)
        sync_dir "$NOTES_SRC" "$NOTES_DST" pull "notes"
        sync_dir "$PROGRESS_SRC" "$PROGRESS_DST" pull "progress"
        ;;
    sync)
        sync_dir "$NOTES_SRC" "$NOTES_DST" sync "notes"
        sync_dir "$PROGRESS_SRC" "$PROGRESS_DST" sync "progress"
        ;;
    *)
        echo "Usage: $0 [push|pull|sync]"
        exit 1
        ;;
esac

echo ""
echo "Sync complete."
echo "  Project notes:     $(ls "$NOTES_SRC" | wc -l) files"
echo "  Obsidian Notes:    $(ls "$NOTES_DST" | wc -l) files"
echo "  Project progress:  $(ls "$PROGRESS_SRC" | wc -l) files"
echo "  Obsidian Progress: $(ls "$PROGRESS_DST" | wc -l) files"
