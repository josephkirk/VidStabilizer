import subprocess

import os

def test_cli_help():
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    result = subprocess.run(["uv", "run", "python", "-m", "stabilizer.cli", "--help"], capture_output=True, text=True, env=env)
    assert result.returncode == 0
    assert "Video Stabilizer" in result.stdout

def test_cli_new_args():
    env = os.environ.copy()
    env["PYTHONPATH"] = "src"
    # Should accept --mode and --mask-center
    result = subprocess.run(
        ["uv", "run", "python", "-m", "stabilizer.cli", "in.mp4", "out.mp4", "--mode", "lock", "--mask-center"],
        capture_output=True, text=True, env=env
    )
    assert result.returncode == 0
