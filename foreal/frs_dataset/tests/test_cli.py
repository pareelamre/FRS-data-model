from __future__ import annotations

import subprocess
import sys


def test_cli_echo() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "frs_dataset", "echo", "hello"], capture_output=True, text=True
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "hello"
