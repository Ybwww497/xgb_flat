"""Train XGB flat walking with mjlab's own train script.

Usage: python train.py Mjlab-Velocity-Flat-XGB [mjlab train options]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import xgb_cc  # noqa: E402,F401  (registers Mjlab-Velocity-Flat-XGB)
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()