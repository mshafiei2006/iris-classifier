import subprocess
import sys
from pathlib import Path


def test_train_script_runs_with_high_accuracy():
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "src/train.py", "--test-size", "0.2", "--random-state", "42"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=True,
    )
    # Simple check: ensure accuracy printed and >= 0.9
    lines = result.stdout.splitlines()
    acc_line = [line for line in lines if line.startswith("Accuracy:")][0]
    accuracy_value = float(acc_line.split()[1])
    assert accuracy_value >= 0.9