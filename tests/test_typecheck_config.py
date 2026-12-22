import subprocess
import sys
from pathlib import Path


def test_default_mypy_enforces_python_311_and_strictness(tmp_path: Path) -> None:
    probe = tmp_path / "version_floor_probe.py"
    probe.write_text(
        "import itertools\n"
        "result = itertools.batched([1, 2], 2)\n"
        "def untyped(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            str(probe),
            "--no-incremental",
            "--cache-dir",
            str(tmp_path / "mypy-cache"),
            "--show-error-codes",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert 'has no attribute "batched"' in result.stdout
    assert "[attr-defined]" in result.stdout
    assert "[no-untyped-def]" in result.stdout
