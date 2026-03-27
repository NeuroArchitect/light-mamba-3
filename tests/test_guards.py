from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from light_mamba_3._guards import ensure_h100_cuda


class GuardTests(unittest.TestCase):
    def test_raises_without_cuda(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                ensure_h100_cuda()

    def test_raises_without_h100(self) -> None:
        with mock.patch("torch.cuda.is_available", return_value=True):
            with mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)):
                with self.assertRaisesRegex(RuntimeError, "H100 / SM90"):
                    ensure_h100_cuda()


if __name__ == "__main__":
    unittest.main()
