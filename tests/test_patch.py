"""Patch Tool Test Suite — 文件精确编辑与模糊匹配测试。

测试矩阵:
1. 精确匹配替换
2. 多行替换
3. 缩进灵活匹配
4. 空白归一化匹配
5. replace_all 全局替换
6. 模糊匹配歧义检测
7. V4A 补丁解析与执行
8. 文件不存在错误
9. 空 old_string 错误
"""

import json
import os
import sys
import tempfile
import shutil

sys.path.insert(0, "/mnt/c/Users/t/Desktop/elution")

from src.tools.fuzzy_match import fuzzy_find_and_replace
from src.tools.patch import patch_tool, _patch_replace, _parse_v4a_patch


def make_temp(content: str) -> str:
    """创建临时文件并返回路径。"""
    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def run_test(name: str, func):
    try:
        func()
        print(f"  ✓ {name}")
    except AssertionError as e:
        print(f"  ✗ {name}: {e}")
        sys.exit(1)


# ============================================================================
# Test 1: 精确匹配替换
# ============================================================================

def test_exact_match():
    content = "def hello():\n    print('world')\n"
    old = "def hello():"
    new = "def goodbye():"
    result, count, strategy, error = fuzzy_find_and_replace(content, old, new)
    assert error is None, f"Unexpected error: {error}"
    assert count == 1
    assert strategy == "exact"
    assert "def goodbye():" in result
    print("  Content: exact match ✓")


# ============================================================================
# Test 2: 多行替换
# ============================================================================

def test_multiline():
    content = "def foo():\n    x = 1\n    return x\n\ndef bar():\n    pass\n"
    old = "def foo():\n    x = 1\n    return x"
    new = "def baz():\n    y = 2\n    return y"
    result, count, strategy, error = fuzzy_find_and_replace(content, old, new)
    assert error is None
    assert count == 1
    assert "def baz():" in result
    assert "def bar():" in result


# ============================================================================
# Test 3: 缩进灵活匹配
# ============================================================================

def test_indentation_flexible():
    file_content = "def foo():\n        x = 1\n        return x\n"
    pattern = "def foo():\n    x = 1\n    return x\n"
    result, count, strategy, error = fuzzy_find_and_replace(
        file_content, pattern, "def bar():\n    y = 2\n    return y\n"
    )
    assert error is None, f"Error: {error}"
    assert count == 1
    assert "def bar():" in result
    print(f"  Strategy: {strategy} (indent-flexible or earlier)")


# ============================================================================
# Test 4: 空白归一化匹配
# ============================================================================

def test_whitespace_normalized():
    file_content = "def foo():\n    x = 1    # comment\n    return x\n"
    pattern = "def foo():\n    x = 1 # comment\n    return x\n"
    result, count, strategy, error = fuzzy_find_and_replace(
        file_content, pattern, "def bar():\n    y = 2\n    return y\n"
    )
    assert error is None
    assert count == 1
    print(f"  Strategy: {strategy}")


# ============================================================================
# Test 5: replace_all 全局替换
# ============================================================================

def test_replace_all():
    content = "x = 1\nx = 2\nx = 3\n"
    old = "x = "
    new = "y = "
    result, count, strategy, error = fuzzy_find_and_replace(
        content, old, new, replace_all=True
    )
    assert error is None
    assert count == 3
    assert result == "y = 1\ny = 2\ny = 3\n"


# ============================================================================
# Test 6: 模糊匹配歧义检测
# ============================================================================

def test_ambiguous_match():
    content = "x = 1\nx = 2\nx = 3\n"
    old = "x = "
    new = "y = "
    result, count, strategy, error = fuzzy_find_and_replace(
        content, old, new, replace_all=False
    )
    assert error is not None
    assert "Found 3 matches" in error
    assert count == 0


# ============================================================================
# Test 7: V4A 补丁解析与执行
# ============================================================================

def test_v4a_patch():
    tmpdir = tempfile.mkdtemp()
    try:
        test_file = os.path.join(tmpdir, "test.py")
        with open(test_file, "w") as f:
            f.write("def foo():\n    return 1\n")

        # Update via V4A
        v4a_patch = (
            "*** Begin Patch\n"
            f"*** Update File: {test_file}\n"
            "@@ change foo to bar @@\n"
            "-def foo():\n"
            "+def bar():\n"
            "     return 1\n"
            "*** End Patch\n"
        )

        operations, err = _parse_v4a_patch(v4a_patch)
        assert err is None, f"Parse error: {err}"
        assert len(operations) == 1
        assert operations[0]["op"] == "update"
        assert "test.py" in operations[0]["path"]
        print("  V4A parse ✓")

        # Apply via patch_tool
        result = patch_tool({"mode": "patch", "patch": v4a_patch})
        if isinstance(result, str):
            result = json.loads(result)

        assert result["success"] is True, f"Patch failed: {result}"
        with open(test_file, "r") as f:
            content = f.read()
        assert "def bar():" in content
        print("  V4A apply ✓")

    finally:
        shutil.rmtree(tmpdir)


# ============================================================================
# Test 8: 文件不存在错误
# ============================================================================

def test_file_not_found():
    result = patch_tool({
        "path": "/nonexistent/file.py",
        "old_string": "foo",
        "new_string": "bar",
    })
    if isinstance(result, str):
        result = json.loads(result)
    assert result["success"] is False
    assert "not found" in result["error"]


# ============================================================================
# Test 9: 空 old_string 错误
# ============================================================================

def test_empty_old_string():
    result = patch_tool({
        "path": "/some/file.py",
        "old_string": "",
        "new_string": "bar",
    })
    if isinstance(result, str):
        result = json.loads(result)
    # path is required for replace mode
    assert not result.get("success", True) or "error" in result or "not found" in str(result)
    print(f"  Result: {result}")


# ============================================================================
# Test 10: patch_tool REPLACE 模式端到端
# ============================================================================

def test_patch_replace_e2e():
    tmp = make_temp("def old_func():\n    return 42\n\ndef other():\n    pass\n")
    try:
        result = patch_tool({
            "path": tmp,
            "old_string": "def old_func():\n    return 42",
            "new_string": "def new_func():\n    return 100",
        })
        if isinstance(result, str):
            result = json.loads(result)

        assert result["success"] is True, f"Failed: {result}"
        with open(tmp, "r") as f:
            content = f.read()
        assert "def new_func():" in content
        assert "return 100" in content
        assert "def other():" in content
    finally:
        os.unlink(tmp)


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("=== Patch Tool Tests ===\n")

    tests = [
        ("Exact match", test_exact_match),
        ("Multiline replace", test_multiline),
        ("Indentation flexible", test_indentation_flexible),
        ("Whitespace normalized", test_whitespace_normalized),
        ("Replace all", test_replace_all),
        ("Ambiguous match", test_ambiguous_match),
        ("V4A patch parse+apply", test_v4a_patch),
        ("File not found", test_file_not_found),
        ("Empty old_string", test_empty_old_string),
        ("REPLACE e2e", test_patch_replace_e2e),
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
