"""C++, compiled with g++."""

from __future__ import annotations

from app.execution.compiled_runner import CompiledRunner


class CppRunner(CompiledRunner):
    name = "cpp"
    base_flags = ("-std=c++20", "-O2", "-pthread", "-I.")
    default_test_entry = "tests/test_main.cpp"
    min_compile_timeout_s = 30.0
