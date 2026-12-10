from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_nextqa_demo import SCENE, find_extracted_scene


class PrepareNextQATest(unittest.TestCase):
    def test_finds_scene_extracted_under_dataset_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            repository_root = Path(temporary)
            scene = (
                repository_root
                / "课程数据"
                / "HSGG_NEXTQA_JSON"
                / "hsgg_every30_outputs"
                / SCENE
            )
            scene.mkdir(parents=True)

            self.assertEqual(find_extracted_scene(repository_root), scene)

    def test_returns_none_when_scene_is_not_available(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIsNone(find_extracted_scene(Path(temporary)))
