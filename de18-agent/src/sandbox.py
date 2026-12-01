"""
Tool python_exec: chạy code Python do tác tử sinh ra, trong một sandbox
"best-effort" không có Docker (môi trường dev không chạy được Docker daemon).

Ba lớp phòng thủ:
  1. Kiểm tra AST tĩnh: chặn các import/tên nguy hiểm trước khi chạy
     (mạng, filesystem ngoài, chạy lệnh hệ thống, eval/exec lồng nhau).
  2. Chạy trong tiến trình con (subprocess) riêng, không phải trong tiến
     trình của agent — code lỗi hoặc crash không làm chết agent.
  3. Giới hạn tài nguyên (RAM, CPU, thời gian) bằng `resource` + timeout.

LƯU Ý: đây KHÔNG mạnh bằng Docker `--network none`. Nếu máy có Docker
chạy được, nên dùng bản Docker (xem tài liệu kế hoạch mục 6.4a). Sandbox
này chỉ đủ dùng để nộp đồ án đúng hạn, không nên dùng cho dữ liệu nhạy cảm
hoặc môi trường sản xuất thật.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path

# Module `resource` và `preexec_fn` chỉ có trên Unix.
# Trên Windows: KHÔNG giới hạn RAM/CPU, chỉ có timeout.
IS_WINDOWS = sys.platform == "win32"
if not IS_WINDOWS:
    import resource

# Các tên/module bị cấm xuất hiện trong code — chặn truy cập mạng, hệ thống,
# file ngoài sandbox, và các cách "lách" qua eval/exec/import động.
BANNED_NAMES = {
    "socket", "requests", "urllib", "http", "ftplib", "smtplib",
    "subprocess", "os", "sys", "shutil", "pathlib", "importlib",
    "ctypes", "multiprocessing", "threading",
    "eval", "exec", "compile", "__import__", "open",
}

MAX_OUTPUT_CHARS = 4000


@dataclass
class SandboxResult:
    ok: bool
    output: str
    error: str | None = None


def _static_check(code: str) -> str | None:
    """Trả về chuỗi lỗi nếu code chứa tên/import bị cấm, None nếu an toàn."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"Lỗi cú pháp: {e}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module.split(".")[0])
            for n in names:
                if n in BANNED_NAMES:
                    return f"Import bị cấm trong sandbox: '{n}'"
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f"Tên bị cấm trong sandbox: '{node.id}'"
        if isinstance(node, ast.Attribute) and node.attr in {"system", "popen", "fork"}:
            return f"Gọi hàm bị cấm trong sandbox: '.{node.attr}'"
    return None


def _limit_resources(max_mem_bytes: int, max_cpu_seconds: int):
    """Chạy trong preexec_fn của subprocess để giới hạn RAM và CPU của tiến trình con."""
    def _setter():
        resource.setrlimit(resource.RLIMIT_AS, (max_mem_bytes, max_mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_seconds, max_cpu_seconds))
        # Không cho tạo file mới ngoài những gì cần (giới hạn số file descriptor mở).
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    return _setter


def python_exec(
    code: str,
    timeout: int = 10,
    max_mem_mb: int = 256,
    allowed_data_dir: str | None = None,
) -> SandboxResult:
    """Chạy `code` trong một tiến trình Python con, không mạng, có giới hạn.

    Args:
        code: mã Python do tác tử sinh ra (ví dụ tính toán trên kết quả sql_query).
        timeout: số giây tối đa được chạy.
        max_mem_mb: giới hạn RAM (MB).
        allowed_data_dir: nếu có, code được phép đọc file CSV/JSON trong thư mục
            này qua biến `DATA_DIR` (không được ghi).
    """
    err = _static_check(code)
    if err is not None:
        return SandboxResult(ok=False, output="", error=f"REJECTED: {err}")

    with tempfile.TemporaryDirectory() as d:
        script_path = Path(d) / "snippet.py"
        header = textwrap.dedent(f"""
            # Bootstrap: chặn socket ở tầng runtime (phòng khi static check bỏ sót).
            import builtins
            DATA_DIR = {allowed_data_dir!r}

            class _NoNetwork:
                def __getattr__(self, name):
                    raise RuntimeError("Mạng bị chặn trong sandbox")

            import sys as _sys
            _sys.modules['socket'] = _NoNetwork()
        """)
        script_path.write_text(header + "\n" + code, encoding="utf-8")

        run_kwargs = {}
        if not IS_WINDOWS:
            run_kwargs["preexec_fn"] = _limit_resources(max_mem_mb * 1024 * 1024, timeout + 1)

        try:
            proc = subprocess.run(
                # -I: cô lập khỏi env/site của host; -X utf8: stdout/stderr của
                # tiến trình con luôn là UTF-8 (Windows mặc định dùng cp125x).
                [sys.executable, "-I", "-X", "utf8", str(script_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=d,
                **run_kwargs,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(ok=False, output="", error=f"ERROR: timeout sau {timeout}s")

        if proc.returncode != 0:
            return SandboxResult(ok=False, output=proc.stdout[-MAX_OUTPUT_CHARS:],
                                  error=proc.stderr[-MAX_OUTPUT_CHARS:])
        return SandboxResult(ok=True, output=proc.stdout[-MAX_OUTPUT_CHARS:])


if __name__ == "__main__":
    # Tự kiểm tra nhanh khi chạy trực tiếp file này.
    print(python_exec("print(1 + 1)"))
    print(python_exec("import socket; socket.socket()"))
    print(python_exec("import os; os.system('echo hack')"))
    print(python_exec("while True: pass", timeout=2))
