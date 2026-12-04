import tempfile
import unittest
from pathlib import Path
from scripts.extract_css_wavlm_audio import css_test_audio_rows


class TestCSSTestAudioPaths(unittest.TestCase):
    def test_resolves_only_css_ids_in_official_layout(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            directory=root/"Session5"/"sentences"/"wav"/"Ses05F_impro07"
            directory.mkdir(parents=True)
            ids=["Ses05F_impro07_F010","Ses05F_impro07_M009"]
            for uid in ids+["Ses05F_impro07_F011"]:
                (directory/f"{uid}.wav").touch()
            rows=css_test_audio_rows(ids,root)
            self.assertEqual([uid for uid,_ in rows],sorted(ids))
            self.assertEqual([path.stem for _,path in rows],sorted(ids))

    def test_missing_wave_fails_instead_of_skipping(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                css_test_audio_rows(["Ses05F_impro07_F010"],Path(root))

    def test_rejects_non_test_or_unsafe_id(self):
        with tempfile.TemporaryDirectory() as root:
            for uid in ("Ses01F_impro07_F010","Ses05F_impro07/../F010"):
                with self.assertRaises(ValueError):
                    css_test_audio_rows([uid],Path(root))


if __name__=="__main__":
    unittest.main()
