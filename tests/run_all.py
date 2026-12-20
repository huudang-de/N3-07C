"""Chạy toàn bộ bộ kiểm thử của dự án N3-07C chỉ bằng một lệnh.

Cách dùng:
    PYTHONPATH=. python tests/run_all.py
    PYTHONPATH=. python tests/run_all.py --fast   # Bỏ qua test train PyTorch CPU nặng
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAST_TESTS = [
    "tests/test_config_and_auto_qc.py",
    "tests/test_splits_and_gt.py",
    "tests/test_mining_and_eval_a.py",
    "tests/test_eval_layer_b.py",
    "tests/test_export_web_data.py",
]
SLOW_TESTS = [
    "tests/test_pointpillars.py",
]


def main() -> None:
    """Chạy lần lượt tất cả các tệp kiểm thử và dừng ngay nếu có lỗi."""
    p = argparse.ArgumentParser(description="Chạy toàn bộ kiểm thử N3-07C")
    p.add_argument("--fast", action="store_true", help="Bỏ qua test train PointPillars trên CPU")
    args = p.parse_args()

    suites = list(FAST_TESTS) + ([] if args.fast else list(SLOW_TESTS))
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    for rel in suites:
        print(f"==> Running {rel} ...")
        subprocess.run([sys.executable, str(ROOT / rel)], cwd=str(ROOT), env=env, check=True)
    print(f"\nALL {len(suites)} TEST SUITES PASSED!")


if __name__ == "__main__":
    main()
