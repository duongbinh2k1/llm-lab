"""Run summarize.sh on sample_logs/ the way a shell would, and show what lands on stdout and stderr."""

import subprocess

for args in (["sample_logs"], ["no_such_dir"]):
    result = subprocess.run(["bash", "summarize.sh", *args], capture_output=True, text=True, check=False)
    print(f"$ bash summarize.sh {' '.join(args)}   (exit {result.returncode})")
    print("stdout:", result.stdout, sep="\n", end="")
    print("stderr:", result.stderr, sep="\n", end="")
    print()
