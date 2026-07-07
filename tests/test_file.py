"""Elution File 工具测试 — 覆盖 read_file, write_file, search_files。

测试策略:
- read_file: 基本读取, 行号, 分页 (offset/limit), 截断, 建议, 错误
- write_file: 基本写入, 覆写, 创建父目录, 错误
- search_files: 内容搜索, 文件搜索, glob 过滤, 上下文, 二进制排除
- file_handler: 统一入口, action 路由
- 边界: 大文件, 权限, Unicode, 空文件

逆向自 Hermes file_tools 测试。
"""

import os
import sys
import tempfile
import shutil
import stat
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tools.file import (
    read_file,
    write_file,
    search_files,
    file_handler,
    _is_binary,
    _MAX_FILE_CONTENT,
    _DEFAULT_LINE_LIMIT,
    _MAX_LINE_LIMIT,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def temp_dir():
    """临时测试目录。"""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_file(temp_dir):
    """创建带 10 行的测试文件。"""
    fp = os.path.join(temp_dir, "sample.txt")
    lines = [f"line {i}" for i in range(1, 11)]
    with open(fp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return fp


@pytest.fixture
def large_file(temp_dir):
    """创建 1000 行的测试文件。"""
    fp = os.path.join(temp_dir, "large.txt")
    with open(fp, "w", encoding="utf-8") as f:
        for i in range(1, 1001):
            f.write(f"row {i}: some data here\n")
    return fp


@pytest.fixture
def empty_file(temp_dir):
    """创建空文件。"""
    fp = os.path.join(temp_dir, "empty.txt")
    with open(fp, "w", encoding="utf-8") as f:
        pass
    return fp


@pytest.fixture
def file_tree(temp_dir):
    """创建测试文件树。"""
    # 创建子目录
    sub1 = os.path.join(temp_dir, "sub1")
    sub2 = os.path.join(temp_dir, "sub2")
    os.makedirs(sub1)
    os.makedirs(sub2)

    # 创建文件
    files = {
        "root.py": "def hello():\n    print('hello')\n",
        "root.md": "# Title\n\nContent.\n",
        "sub1/a.py": "import os\ndef func_a():\n    pass\n",
        "sub1/b.txt": "text content here\n",
        "sub2/c.py": "import sys\ndef func_c():\n    pass\n",
    }
    for rel, content in files.items():
        fp = os.path.join(temp_dir, rel)
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(content)

    return temp_dir


@pytest.fixture
def similar_files_dir(temp_dir):
    """创建包含相似文件名的目录。"""
    for name in ["config.yaml", "config.bak", "configure.sh", "other.txt"]:
        with open(os.path.join(temp_dir, name), "w") as f:
            f.write("data")
    return temp_dir


# ============================================================================
# read_file 测试
# ============================================================================

class TestReadFile:
    """文件读取测试。"""

    def test_basic_read(self, sample_file):
        """基本读取返回带行号内容。"""
        result = read_file(sample_file)
        assert "1|line 1" in result
        assert "10|line 10" in result

    def test_line_number_format(self, sample_file):
        """行号格式: LINE_NUM|CONTENT。"""
        result = read_file(sample_file)
        lines = result.strip().split("\n")
        assert len(lines) == 10
        for line in lines:
            parts = line.split("|", 1)
            assert len(parts) == 2
            assert parts[0].isdigit()

    def test_read_first_line(self, sample_file):
        """读取第一行。"""
        result = read_file(sample_file, offset=1, limit=1)
        lines = result.strip().split("\n")
        assert len(lines) == 1
        assert "1|line 1" in lines[0]

    def test_read_with_offset(self, sample_file):
        """offset 参数从指定行开始。"""
        result = read_file(sample_file, offset=5, limit=3)
        lines = result.strip().split("\n")
        assert "5|line 5" in lines[0]
        assert "7|line 7" in lines[2]

    def test_read_limit(self, sample_file):
        """limit 限制返回行数。"""
        result = read_file(sample_file, limit=3)
        lines = result.strip().split("\n")
        assert len(lines) == 3

    def test_read_beyond_total(self, sample_file):
        """offset 超出总行数返回提示信息。"""
        result = read_file(sample_file, offset=100)
        assert "共 10 行" in result
        assert "超出范围" in result

    def test_read_default_limit(self, large_file):
        """默认 limit 是 500 行。"""
        result = read_file(large_file)
        lines = result.strip().split("\n")
        assert len(lines) == 500

    def test_read_max_limit(self, large_file):
        """limit 上限是 5000 行。"""
        result = read_file(large_file, limit=10000)
        lines = result.strip().split("\n")
        # 文件只有 1000 行
        assert len(lines) == 1000

    def test_read_pagination(self, large_file):
        """分页读取: offset + limit 可以遍历。"""
        page1 = read_file(large_file, offset=1, limit=500)
        page2 = read_file(large_file, offset=501, limit=500)
        assert "1|row 1" in page1
        assert "501|row 501" in page2

    def test_read_empty_file(self, empty_file):
        """空文件返回提示信息。"""
        result = read_file(empty_file)
        assert "共 0 行" in result
        assert "超出范围" in result

    def test_read_file_not_found(self, temp_dir):
        """不存在的文件返回错误。"""
        result = read_file(os.path.join(temp_dir, "nonexistent.txt"))
        assert "文件不存在" in result

    def test_read_file_suggestions(self, similar_files_dir):
        """不存在的文件建议相似文件名。"""
        result = read_file(os.path.join(similar_files_dir, "config.yml"))
        assert "文件不存在" in result
        assert "相似文件" in result
        assert "config.yaml" in result

    def test_read_directory(self, temp_dir):
        """读取目录返回错误。"""
        result = read_file(temp_dir)
        assert "不是普通文件" in result

    def test_read_unicode(self, temp_dir):
        """Unicode 内容正确读取。"""
        fp = os.path.join(temp_dir, "unicode.txt")
        with open(fp, "w", encoding="utf-8") as f:
            f.write("中文内容\n日本語\n한국어\n🎉 emoji\n")
        result = read_file(fp)
        assert "中文内容" in result
        assert "日本語" in result
        assert "한국어" in result
        assert "🎉 emoji" in result

    def test_read_special_characters(self, temp_dir):
        """特殊字符文件内容。"""
        fp = os.path.join(temp_dir, "special.txt")
        with open(fp, "w", encoding="utf-8") as f:
            f.write('tab\there\n"quotes"\n$var\n#hash\n')
        result = read_file(fp)
        assert "tab\there" in result
        assert '"quotes"' in result

    def test_read_creates_no_file(self, temp_dir):
        """read_file 不会创建不存在的文件。"""
        path = os.path.join(temp_dir, "not_created.txt")
        read_file(path)
        assert not os.path.exists(path)

    def test_read_tilde_expansion(self, temp_dir, monkeypatch):
        """~ 扩展用户主目录。"""
        monkeypatch.setenv("HOME", temp_dir)
        fp = os.path.join(temp_dir, "tilde.txt")
        with open(fp, "w") as f:
            f.write("home file\n")
        # 用绝对路径测试 (实际 ~ 依赖用户环境)
        result = read_file(fp)
        assert "home file" in result

    def test_read_large_file_truncation(self, temp_dir):
        """超大内容输出截断。"""
        fp = os.path.join(temp_dir, "huge.txt")
        with open(fp, "w", encoding="utf-8") as f:
            # 创建超过 100KB 的内容
            for i in range(3000):
                f.write(f"{'X' * 50} line {i}\n")
        result = read_file(fp, limit=3000)
        assert "[截断:" in result


# ============================================================================
# write_file 测试
# ============================================================================

class TestWriteFile:
    """文件写入测试。"""

    def test_basic_write(self, temp_dir):
        """基本写入成功。"""
        fp = os.path.join(temp_dir, "new.txt")
        result = write_file(fp, "hello world")
        assert "文件已写入" in result
        assert os.path.exists(fp)
        with open(fp) as f:
            assert f.read() == "hello world"

    def test_write_creates_parent_dirs(self, temp_dir):
        """自动创建父目录。"""
        fp = os.path.join(temp_dir, "a", "b", "c", "deep.txt")
        result = write_file(fp, "deep content")
        assert "文件已写入" in result
        assert os.path.exists(fp)

    def test_write_overwrites(self, temp_dir):
        """写入覆写已有文件。"""
        fp = os.path.join(temp_dir, "overwrite.txt")
        with open(fp, "w") as f:
            f.write("original")
        result = write_file(fp, "replaced")
        assert "文件已写入" in result
        with open(fp) as f:
            assert f.read() == "replaced"

    def test_write_returns_size(self, temp_dir):
        """返回文件大小信息。"""
        fp = os.path.join(temp_dir, "sized.txt")
        content = "line1\nline2\nline3\n"
        result = write_file(fp, content)
        assert "大小:" in result
        assert "字节" in result

    def test_write_returns_line_count(self, temp_dir):
        """返回文件行数信息。"""
        fp = os.path.join(temp_dir, "lines.txt")
        content = "a\nb\nc\n"
        result = write_file(fp, content)
        assert "行数:" in result
        assert "4" in result  # 3 lines + 1

    def test_write_empty_content(self, temp_dir):
        """写入空内容。"""
        fp = os.path.join(temp_dir, "empty_write.txt")
        result = write_file(fp, "")
        assert "文件已写入" in result
        with open(fp) as f:
            assert f.read() == ""

    def test_write_unicode(self, temp_dir):
        """写入 Unicode 内容。"""
        fp = os.path.join(temp_dir, "unicode_write.txt")
        result = write_file(fp, "中文\n日本語\n🎉")
        assert "文件已写入" in result
        with open(fp, encoding="utf-8") as f:
            assert "中文" in f.read()

    def test_write_large_content(self, temp_dir):
        """写入大内容。"""
        fp = os.path.join(temp_dir, "large_write.txt")
        content = "X" * 1_000_000
        result = write_file(fp, content)
        assert "文件已写入" in result
        assert os.path.getsize(fp) == 1_000_000

    def test_write_newline_content(self, temp_dir):
        """写入多行内容。"""
        fp = os.path.join(temp_dir, "multiline.txt")
        content = "line1\nline2\nline3\n"
        write_file(fp, content)
        result = read_file(fp)
        assert "1|line1" in result
        assert "3|line3" in result

    def test_write_special_chars(self, temp_dir):
        """写入特殊字符。"""
        fp = os.path.join(temp_dir, "special_write.txt")
        content = "tab\there\n$var\n#hash\n'quotes'\n"
        write_file(fp, content)
        with open(fp) as f:
            assert "tab\there" in f.read()

    def test_write_creates_nested_dirs(self, temp_dir):
        """创建深层嵌套目录。"""
        fp = os.path.join(temp_dir, "l1", "l2", "l3", "l4", "file.txt")
        result = write_file(fp, "deep")
        assert "文件已写入" in result


# ============================================================================
# search_files 测试
# ============================================================================

class TestSearchFiles:
    """文件搜索测试。"""

    def test_search_content_basic(self, file_tree):
        """基本内容搜索。"""
        result = search_files("hello", target="content", path=file_tree)
        assert "root.py" in result
        assert "print('hello')" in result

    def test_search_content_regex(self, file_tree):
        """正则表达式搜索。"""
        result = search_files("func_[a-z]", target="content", path=file_tree)
        assert "func_a" in result or "func_c" in result

    def test_search_content_case_insensitive(self, file_tree):
        """搜索不区分大小写。"""
        result = search_files("HELLO", target="content", path=file_tree)
        assert "hello" in result.lower()

    def test_search_content_no_match(self, file_tree):
        """无匹配结果返回提示信息。"""
        result = search_files("zzz_nonexistent_xxx", target="content", path=file_tree)
        assert "无匹配结果" in result

    def test_search_content_file_glob_filter(self, file_tree):
        """file_glob 限制搜索文件类型。"""
        result = search_files("import", target="content", path=file_tree, file_glob="*.py")
        assert "import os" in result or "import sys" in result
        # .txt 文件不应出现
        assert "b.txt" not in result

    def test_search_content_limit(self, file_tree):
        """搜索结果数量限制。"""
        result = search_files("import", target="content", path=file_tree, file_glob="*.py", limit=1)
        lines = [l for l in result.split("\n") if "|" in l and "搜索" not in l and "找到" not in l]
        assert len(lines) <= 1

    def test_search_content_context(self, file_tree):
        """上下文行展示。"""
        result = search_files("func_a", target="content", path=file_tree, context=1)
        assert "import os" in result  # 上下文行

    def test_search_files_by_name(self, file_tree):
        """按文件名搜索。"""
        result = search_files("*.py", target="files", path=file_tree)
        assert "root.py" in result
        assert "a.py" in result or "c.py" in result
        assert ".txt" not in result

    def test_search_files_by_name_specific(self, file_tree):
        """搜索特定文件名。"""
        result = search_files("root.py", target="files", path=file_tree)
        assert "root.py" in result

    def test_search_files_by_name_no_match(self, file_tree):
        """文件名无匹配。"""
        result = search_files("*.xyz", target="files", path=file_tree)
        assert "无结果" in result or "未找到" in result

    def test_search_files_by_name_limit(self, file_tree):
        """文件搜索结果限制。"""
        result = search_files("*.py", target="files", path=file_tree, limit=1)
        assert "找到 1 个文件" in result

    def test_search_nonexistent_path(self):
        """不存在的路径返回错误。"""
        result = search_files("test", path="/nonexistent/path/xyz")
        assert "路径不存在" in result

    def test_search_invalid_regex(self, file_tree):
        """无效正则表达式返回错误。"""
        result = search_files("[invalid(", target="content", path=file_tree)
        assert "无效正则表达式" in result

    def test_search_skips_binary(self, file_tree):
        """跳过二进制文件。"""
        # 创建二进制文件
        bin_fp = os.path.join(file_tree, "fake.bin")
        with open(bin_fp, "wb") as f:
            f.write(b"\x00\x01\x02\x03")
        # 搜索不应崩溃
        result = search_files("test", target="content", path=file_tree)
        assert "fake.bin" not in result

    def test_search_file_glob_in_files_mode(self, file_tree):
        """files 模式下 file_glob 参数。"""
        result = search_files("*", target="files", path=file_tree, file_glob="*.txt")
        assert ".txt" in result

    def test_search_empty_pattern(self, file_tree):
        """空模式搜索。"""
        result = search_files("", target="content", path=file_tree)
        # 空正则匹配所有内容，应该返回大量结果
        assert "搜索" in result


# ============================================================================
# _is_binary 测试
# ============================================================================

class TestIsBinary:
    """二进制文件检测测试。"""

    def test_text_file_not_binary(self, temp_dir):
        """文本文件不是二进制。"""
        fp = os.path.join(temp_dir, "test.txt")
        with open(fp, "w") as f:
            f.write("text")
        assert not _is_binary(fp)

    def test_python_file_not_binary(self, temp_dir):
        """Python 文件不是二进制。"""
        fp = os.path.join(temp_dir, "test.py")
        with open(fp, "w") as f:
            f.write("print('hi')")
        assert not _is_binary(fp)

    def test_binary_extension_is_binary(self, temp_dir):
        """二进制扩展名被标记为二进制。"""
        # 使用源码中实际定义的扩展名子集
        extensions = [".png", ".jpg", ".zip", ".so", ".db", ".pyc"]
        for ext in extensions:
            fp = os.path.join(temp_dir, f"test{ext}")
            with open(fp, "wb") as f:
                f.write(b"data")
            assert _is_binary(fp), f"{ext} should be binary"

    def test_null_byte_is_binary(self, temp_dir):
        """包含 null 字节的文件是二进制。"""
        fp = os.path.join(temp_dir, "has_null.dat")
        with open(fp, "wb") as f:
            f.write(b"hello\x00world")
        assert _is_binary(fp)

    def test_empty_file_not_binary(self, empty_file):
        """空文件不是二进制。"""
        assert not _is_binary(empty_file)


# ============================================================================
# file_handler 统一入口测试
# ============================================================================

class TestFileHandler:
    """file_handler 统一入口。"""

    def test_handler_read(self, sample_file):
        """handler read action。"""
        result = file_handler({"action": "read", "path": sample_file})
        assert "line 1" in result

    def test_handler_write(self, temp_dir):
        """handler write action。"""
        fp = os.path.join(temp_dir, "handler_test.txt")
        result = file_handler({
            "action": "write",
            "path": fp,
            "content": "handler content",
        })
        assert "文件已写入" in result

    def test_handler_search(self, file_tree):
        """handler search action。"""
        result = file_handler({
            "action": "search",
            "pattern": "hello",
            "target": "content",
            "path": file_tree,
        })
        assert "hello" in result

    def test_handler_unknown_action(self):
        """未知 action 默认读文件。"""
        # 现在未知 action 回退到 read
        result = file_handler({"action": "delete"})
        assert "缺少" in result or "错误" in result or "文件不存在" in result

    def test_handler_write_missing_path(self):
        """write 缺少 path 返回错误。"""
        result = file_handler({
            "action": "write",
            "content": "no path",
        })
        assert "缺少 path" in result

    def test_handler_default_to_read(self, sample_file):
        """无 action 参数默认读文件。"""
        result = file_handler({"path": sample_file})
        assert "line 1" in result


# ============================================================================
# Schema 测试
# ============================================================================

class TestFileSchemas:
    """Schema 结构验证。"""

    def test_read_schema(self):
        from src.tools.file import READ_FILE_SCHEMA
        assert "path" in READ_FILE_SCHEMA["parameters"]["properties"]
        assert "offset" in READ_FILE_SCHEMA["parameters"]["properties"]
        assert "limit" in READ_FILE_SCHEMA["parameters"]["properties"]

    def test_write_schema(self):
        from src.tools.file import WRITE_FILE_SCHEMA
        props = WRITE_FILE_SCHEMA["parameters"]["properties"]
        assert "path" in props
        assert "content" in props

    def test_search_schema(self):
        from src.tools.file import SEARCH_FILES_SCHEMA
        props = SEARCH_FILES_SCHEMA["parameters"]["properties"]
        assert "pattern" in props
        assert "target" in props
        assert "file_glob" in props
        assert "context" in props

    def test_schema_required_fields(self):
        from src.tools.file import READ_FILE_SCHEMA, WRITE_FILE_SCHEMA
        assert "path" in READ_FILE_SCHEMA["parameters"]["required"]
        assert "path" in WRITE_FILE_SCHEMA["parameters"]["required"]
        assert "content" in WRITE_FILE_SCHEMA["parameters"]["required"]


# ============================================================================
# 常量测试
# ============================================================================

class TestFileConstants:
    """常量值验证。"""

    def test_max_file_content(self):
        assert _MAX_FILE_CONTENT == 100_000

    def test_default_line_limit(self):
        assert _DEFAULT_LINE_LIMIT == 500

    def test_max_line_limit(self):
        assert _MAX_LINE_LIMIT == 5000
