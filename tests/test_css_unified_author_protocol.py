import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.run_css_unified_author_protocol import (
    EPOCHS, SEED, is_better, method_config, verify_test,
    read_completed, checksum,
)


class TestUnifiedAuthorProtocol(unittest.TestCase):
    def test_original_rounded_f1_and_acc_tie_break(self):
        self.assertTrue(is_better(75.28,75.17,75.27,80.0))
        self.assertTrue(is_better(75.28,75.18,75.28,75.17))
        self.assertFalse(is_better(75.28,75.17,75.28,75.17))
        self.assertFalse(is_better(75.27,99.0,75.28,75.17))

    def test_method_defaults(self):
        self.assertEqual(method_config("original"),{})
        self.assertEqual(method_config("hard_margin")["margin"],.5)
        self.assertEqual(method_config("history_margin")["loss_weight"],.1)
        self.assertEqual(method_config("audio_replace")["audio_dim"],1536)
        self.assertEqual(method_config("audio_fusion")["audio_dim"],3118)

    def test_official_test_coverage(self):
        keys=[f"Ses05_{i}" for i in range(31)]
        ds=SimpleNamespace(keys=keys,videoLabels={
            k:[0]*(53 if i<11 else 52) for i,k in enumerate(keys)
        })
        verify_test(ds)
        ds.videoLabels[keys[0]].pop()
        with self.assertRaises(ValueError):
            verify_test(ds)

    def test_history_must_be_complete_and_match_selected_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"author_test_selected"/"original"
            out.mkdir(parents=True)
            h=[dict(epoch=e,test_wf1=73.,test_acc=73.) for e in range(1,EPOCHS+1)]
            h[105].update(test_wf1=75.28,test_acc=75.17)
            hp=out/"history.json"
            hp.write_text(json.dumps(h))
            r={"arm":"original","epoch":106,"metrics":{"weighted_f1":75.28},
               "protocol":{"test_selection":"best_test_weighted_f1_every_epoch",
                           "training_epochs":EPOCHS,"test_used_to_select_checkpoint":True,
                           "seed":SEED,"train_sessions":[1,2,3,4],"official_test_session":5},
               "history_sha256":checksum(hp)}
            rp=out/"report.json"
            rp.write_text(json.dumps(r))
            read_completed(root,"original")
            r["epoch"]=185
            rp.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                read_completed(root,"original")


if __name__=="__main__":
    unittest.main()
