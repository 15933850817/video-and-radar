#!/usr/bin/env python3
"""Export IMU-stabilized QAG-Fusion++ to ONNX + TorchScript (delegates to export_raspberry_pi.py)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_raspberry_pi import main

if __name__ == "__main__":
    main()
