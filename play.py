"""Play a trained XGB policy with mjlab's own play script.

Usage: python play.py Mjlab-Velocity-Flat-XGB --checkpoint-file <model.pt>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import xgb_cc  # noqa: E402,F401  (registers Mjlab-Velocity-Flat-XGB)
from mjlab.scripts.play import main  # noqa: E402

if __name__ == "__main__":
  main()
