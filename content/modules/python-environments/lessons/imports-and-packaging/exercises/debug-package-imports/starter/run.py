"""Use tinytok the way its users do: from another directory, as a module and as an import."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = os.environ | {"PYTHONPATH": str(ROOT)}  # as if tinytok were installed

COMMANDS = (
    ["-m", "tinytok.cli", "the model is training"],
    ["-m", "tinytok.cli", "--info"],
    ["-c", "import tinytok; print(tinytok.decode(tinytok.encode('loss goes down')))"],
)

with tempfile.TemporaryDirectory() as elsewhere:
    for args in COMMANDS:
        result = subprocess.run(
            [sys.executable, *args], cwd=elsewhere, env=ENV, capture_output=True, text=True, check=False
        )
        error = result.stderr.strip().splitlines()
        print("$ python", " ".join(args), f"(exit {result.returncode})")
        print("  stdout:", result.stdout.rstrip().replace("\n", " | ") or "(empty)")
        print("  stderr:", error[-1] if error else "(empty)")
