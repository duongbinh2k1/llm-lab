"""CUDA C++, compiled with nvcc for the GPU of this machine. Exercises declare `requires_gpu: true`."""

from __future__ import annotations

from app.execution.compiled_runner import CompiledRunner


class CudaRunner(CompiledRunner):
    name = "cuda"
    needs_gpu = True
    # `native`: code for the installed GPU, so nothing is compiled again (from PTX) when the program starts.
    base_flags = ("-std=c++20", "-O2", "-arch=native", "-I.")
    default_test_entry = "tests/test_main.cu"
    min_compile_timeout_s = 60.0  # nvcc runs the host compiler and the device compiler
