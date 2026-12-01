import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sandbox import python_exec


def test_basic_computation_works():
    r = python_exec("print(round((8587.1/8435.7 - 1) * 100, 2))")
    assert r.ok
    assert "1.79" in r.output


def test_network_import_is_blocked():
    r = python_exec("import socket; socket.socket()")
    assert not r.ok
    assert "socket" in r.error


def test_os_system_is_blocked():
    r = python_exec("import os; os.system('echo hack')")
    assert not r.ok


def test_requests_is_blocked():
    r = python_exec("import requests; requests.get('http://example.com')")
    assert not r.ok


def test_infinite_loop_times_out():
    r = python_exec("while True:\n    pass", timeout=2)
    assert not r.ok
    assert "timeout" in r.error.lower()


def test_syntax_error_is_reported():
    r = python_exec("def f(:\n    pass")
    assert not r.ok
