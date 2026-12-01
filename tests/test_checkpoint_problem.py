"""Explain broken checkpoint directories before a tokenizer traceback."""
import os
import tempfile
import unittest
from pathlib import Path

from machaon.checkpointing import checkpoint_problem


class TestCheckpointProblem(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _complete(self) -> Path:
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        (model / "model.safetensors").write_bytes(b"")
        (model / "tokenizer.json").write_text("{}")
        return model

    def test_a_complete_checkpoint_has_no_problem(self):
        self.assertEqual(checkpoint_problem(self._complete()), "")

    def test_an_interrupted_download_is_named(self):
        model = self._complete()
        (model / "model.safetensors.part").write_bytes(b"")
        self.assertIn("unfinished download", checkpoint_problem(model))

    def test_missing_config_weights_and_tokenizer_are_distinguished(self):
        model = self.root / "bare"
        model.mkdir()
        self.assertIn("config.json", checkpoint_problem(model))
        (model / "config.json").write_text("{}")
        self.assertIn("no weight files", checkpoint_problem(model))
        (model / "model.safetensors").write_bytes(b"")
        self.assertIn("no tokenizer files", checkpoint_problem(model))

    def test_an_absolute_missing_path_is_named(self):
        message = checkpoint_problem(self.root / "absent")
        self.assertIn("does not exist", message)
        self.assertIn("machaon fetch", message)

    def test_a_missing_repo_id_is_left_to_the_downloader(self):
        self.assertEqual(checkpoint_problem("Qwen/Qwen2.5-0.5B-Instruct"), "")

    def test_a_relative_path_below_an_existing_folder_is_local(self):
        relative = os.path.relpath(self.root / "absent", os.getcwd())
        self.assertIn("does not exist", checkpoint_problem(relative))

    def test_a_file_is_not_a_checkpoint_directory(self):
        path = self.root / "weights.safetensors"
        path.write_bytes(b"")
        self.assertIn("must be a directory", checkpoint_problem(path))


if __name__ == "__main__":
    unittest.main()
