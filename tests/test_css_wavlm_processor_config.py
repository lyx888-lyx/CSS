import json
import tempfile
import unittest
from pathlib import Path
from scripts.extract_css_wavlm_audio import (
    PINNED_REVISION, OFFICIAL_PROCESSOR, processor_config,
)


class TestWavLMProcessorConfig(unittest.TestCase):
    def test_partial_pinned_snapshot_matches_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot=Path(root)/PINNED_REVISION
            snapshot.mkdir()
            cfg,digest=processor_config(snapshot)
            self.assertEqual(cfg,OFFICIAL_PROCESSOR)
            self.assertFalse(cfg["do_normalize"])
            self.assertEqual(cfg["sampling_rate"],16000)
            (snapshot/"preprocessor_config.json").write_text(
                json.dumps(OFFICIAL_PROCESSOR,indent=2),encoding="utf-8")
            self.assertEqual(processor_config(snapshot),(cfg,digest))

    def test_wrong_cached_configuration_fails(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot=Path(root)/PINNED_REVISION
            snapshot.mkdir()
            cfg=dict(OFFICIAL_PROCESSOR,do_normalize=True)
            (snapshot/"preprocessor_config.json").write_text(
                json.dumps(cfg),encoding="utf-8")
            with self.assertRaises(ValueError):
                processor_config(snapshot)

    def test_unverified_revision_cannot_use_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot=Path(root)/"another-revision"
            snapshot.mkdir()
            with self.assertRaises(FileNotFoundError):
                processor_config(snapshot)


if __name__=="__main__":
    unittest.main()
