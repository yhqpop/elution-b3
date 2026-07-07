"""Search Files Test Suite — 文件搜索与内容搜索测试。

测试矩阵:
1. search_files content 模式: 正则匹配
2. search_files files 模式: glob 匹配
3. search_files 空模式
4. search_files 无效正则
5. search_files file_glob 过滤
6. search_files context 上下文行
7. search_files 二进制文件跳过
8. search_files 大文件跳过
9. search_files limit 限制
10. registry 注册验证
"""

import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.file import search_files, _is_binary


def run_test(name, func):
    try:
        func()
        print(f"  ✓ {name}")
    except AssertionError as e:
        print(f"  ✗ {name}: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"  ✗ {name}: {type(e).__name__}: {e}")
        sys.exit(1)


# ============================================================================
# Test 1: 内容搜索 — 正则匹配
# ============================================================================

def test_content_search_regex():
    test_dir = tempfile.mkdtemp()
    try:
        # 创建测试文件
        with open(os.path.join(test_dir, "test.py"), "w") as f:
            f.write("def hello():\n    print('world')\n\ndef goodbye():\n    pass\n")

        result = search_files(
            pattern="def\\s+\\w+",
            target="content",
            path=test_dir,
            limit=10,
        )

        assert "hello" in result, f"Should find 'hello': {result}"
        assert "goodbye" in result, f"Should find 'goodbye': {result}"
        assert ":" in result  # 应该有冒号分隔符
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 2: 文件搜索 — glob 匹配
# ============================================================================

def test_files_search_glob():
    test_dir = tempfile.mkdtemp()
    try:
        # 创建测试文件
        open(os.path.join(test_dir, "main.py"), "w").close()
        open(os.path.join(test_dir, "utils.py"), "w").close()
        open(os.path.join(test_dir, "README.md"), "w").close()
        os.makedirs(os.path.join(test_dir, "sub"), exist_ok=True)
        open(os.path.join(test_dir, "sub", "helper.py"), "w").close()

        result = search_files(
            pattern="*.py",
            target="files",
            path=test_dir,
            limit=10,
        )

        assert "main.py" in result
        assert "utils.py" in result
        assert "helper.py" in result
        assert "README.md" not in result  # .md 不应出现
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 3: 空模式处理
# ============================================================================

def test_empty_pattern():
    result = search_files(pattern="", target="content", path=".")
    assert "无匹配" in result or "No match" in result or "0" in result


# ============================================================================
# Test 4: 无效正则表达式
# ============================================================================

def test_invalid_regex():
    result = search_files(pattern="[invalid(regex", target="content", path=".")
    assert "错误" in result or "error" in result.lower()


# ============================================================================
# Test 5: file_glob 过滤
# ============================================================================

def test_file_glob_filter():
    test_dir = tempfile.mkdtemp()
    try:
        with open(os.path.join(test_dir, "app.py"), "w") as f:
            f.write("import os\nimport sys\n")
        with open(os.path.join(test_dir, "config.js"), "w") as f:
            f.write("const os = require('os');\n")

        result = search_files(
            pattern="import",
            target="content",
            path=test_dir,
            file_glob="*.py",
        )

        # "import" 应该只在 .py 中匹配
        assert "app.py" in result
        assert "config.js" not in result  # .js 被 glob 过滤了
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 6: context 上下文行
# ============================================================================

def test_context_lines():
    test_dir = tempfile.mkdtemp()
    try:
        with open(os.path.join(test_dir, "test.py"), "w") as f:
            f.write("line1\nline2\nline3_match\nline4\nline5\n")

        result = search_files(
            pattern="match",
            target="content",
            path=test_dir,
            context=1,
        )

        assert "line2" in result  # 上一行
        assert "line3_match" in result  # 匹配行
        assert "line4" in result  # 下一行
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 7: 二进制文件跳过
# ============================================================================

def test_binary_file_skipped():
    test_dir = tempfile.mkdtemp()
    try:
        # 创建二进制文件
        with open(os.path.join(test_dir, "image.png"), "wb") as f:
            f.write(b"\\x89PNG\\r\\n\\x1a\\n\\x00\\x00\\x00")

        assert _is_binary(os.path.join(test_dir, "image.png"))

        # 也测试 .pyc 扩展名
        pyc_path = os.path.join(test_dir, "module.pyc")
        open(pyc_path, "wb").close()
        assert _is_binary(pyc_path)
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 8: limit 限制
# ============================================================================

def test_limit():
    test_dir = tempfile.mkdtemp()
    try:
        # 创建包含 10 个匹配的文件
        with open(os.path.join(test_dir, "test.py"), "w") as f:
            for i in range(10):
                f.write(f"def func_{i}():\n    pass\n")

        result = search_files(
            pattern="def func_",
            target="content",
            path=test_dir,
            limit=3,
        )

        # 数结果中的匹配行 (每行以 test.py: 开头)
        match_lines = [l for l in result.split("\n") if "test.py:" in l and "def func_" in l]
        assert len(match_lines) <= 3, f"Expected <= 3 result lines, got {len(match_lines)}"
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 9: 不存在的目录
# ============================================================================

def test_nonexistent_directory():
    result = search_files(
        pattern="test",
        target="content",
        path="/nonexistent/path/12345",
    )
    assert "错误" in result or "error" in result.lower()


# ============================================================================
# Test 10: 路径不存在的文件搜索
# ============================================================================

def test_files_search_no_match():
    test_dir = tempfile.mkdtemp()
    try:
        open(os.path.join(test_dir, "only.txt"), "w").close()

        result = search_files(
            pattern="*.py",
            target="files",
            path=test_dir,
        )

        assert "无结果" in result or "not found" in result.lower() or "0" in result
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# Test 11: registry 注册验证
# ============================================================================

def test_registry_search_files():
    from src.tools.registry import ToolRegistry

    registry = ToolRegistry(auto_load=True)
    entry = registry.get_entry("search_files")
    assert entry is not None, "search_files should be registered"
    assert entry.toolset == "file"


# ============================================================================
# Test 12: 大小写不敏感匹配
# ============================================================================

def test_case_insensitive():
    test_dir = tempfile.mkdtemp()
    try:
        with open(os.path.join(test_dir, "test.py"), "w") as f:
            f.write("HELLO World\nhello WORLD\nHello world\n")

        result = search_files(
            pattern="hello",
            target="content",
            path=test_dir,
        )

        # 应该匹配所有三行 (大小写不敏感)
        line_count = result.count("test.py")
        assert line_count >= 3, f"Expected 3 lines, got {line_count}"
    finally:
        shutil.rmtree(test_dir, ignore_errors=True)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=== Search Files Tests ===\n")

    tests = [
        ("content search regex", test_content_search_regex),
        ("files search glob", test_files_search_glob),
        ("empty pattern", test_empty_pattern),
        ("invalid regex", test_invalid_regex),
        ("file_glob filter", test_file_glob_filter),
        ("context lines", test_context_lines),
        ("binary file skipped", test_binary_file_skipped),
        ("limit enforced", test_limit),
        ("nonexistent directory", test_nonexistent_directory),
        ("files search no match", test_files_search_no_match),
        ("registry registration", test_registry_search_files),
        ("case insensitive", test_case_insensitive),
    ]

    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✓ {name}")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ {name}: {type(e).__name__}: {e}")
            failed += 1

    print(f"\n{'=' * 40}")
    print(f"Results: {passed}/{passed + failed} passed")
    if failed:
        print(f"FAILED: {failed} test(s)")
        sys.exit(1)
    else:
        print("ALL TESTS PASSED ✓")
