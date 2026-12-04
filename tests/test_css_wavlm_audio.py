import unittest
from types import SimpleNamespace


class FakeDataset(SimpleNamespace):
    def __len__(self):
        return len(self.keys)

import numpy as np
from research.css_wavlm_audio import fit_stats,apply_audio,AUDIO_DIMS
from scripts.extract_css_wavlm_audio import DIM
from scripts.run_css_wavlm_audio import protocol
from scripts.run_css_regularization_mixup import protocol as old_protocol


class TestWavLMAudio(unittest.TestCase):
    def setUp(self):
        self.ds=FakeDataset(keys=["a","b"],videoIDs={"a":["u","v"],"b":["w"]},
            videoAudio={"a":np.ones((2,1582),np.float32),"b":np.ones((1,1582),np.float32)})
        self.cache={"u":np.zeros(DIM,np.float32),"v":np.full(DIM,2.,np.float32),
                    "w":np.full(DIM,100.,np.float32)}

    def test_fold_stats_do_not_use_validation(self):
        mean,std=fit_stats(self.ds,[0],self.cache)
        np.testing.assert_allclose(mean,1)
        np.testing.assert_allclose(std,1)

    def test_concat_keeps_original_and_aligns_ids(self):
        stats=fit_stats(self.ds,[0],self.cache)
        apply_audio(self.ds,"audio_fusion",self.cache,stats)
        self.assertEqual(self.ds.videoAudio["a"].shape,(2,AUDIO_DIMS["audio_fusion"]))
        np.testing.assert_allclose(self.ds.videoAudio["a"][:,:1582],1)
        np.testing.assert_allclose(self.ds.videoAudio["a"][0,1582:],-1)
        np.testing.assert_allclose(self.ds.videoAudio["a"][1,1582:],1)

    def test_replacement_and_missing_id(self):
        stats=fit_stats(self.ds,[0],self.cache)
        with self.assertRaises(ValueError):
            apply_audio(self.ds,"audio_replace",{k:v for k,v in self.cache.items() if k!="w"},stats)
        apply_audio(self.ds,"audio_replace",self.cache,stats)
        self.assertEqual(self.ds.videoAudio["a"].shape,(2,DIM))

    def test_baseline_protocol_and_dimensions(self):
        self.assertEqual(protocol("baseline"),old_protocol("baseline"))
        self.assertEqual(protocol("audio_replace")["audio_dim"],1536)
        self.assertEqual(protocol("audio_fusion")["audio_dim"],3118)


if __name__=="__main__":
    unittest.main()
