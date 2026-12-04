# Unified CSS author-style reproduction benchmark

This is the historical author-style TEST-selected benchmark, not an independent
generalization evaluation. Session5 has already been repeatedly exposed. Every
arm is compared under the same 200-epoch evaluation budget. Do not report these
peaks as unbiased test estimates or silently mix them with earlier validation-
selected/fixed-epoch scores. A later confirmatory assessment requires a separate
evaluation protocol/data not used to select methods.

## Contract

- Original V12 seed61078, all 120 train dialogues (5810 turns), 31 TEST
  dialogues (1623 turns), no validation subtraction, 200 epochs, batch32.
- Original CSS initialization, Adam lr1e-4 wd1e-5, original class weights,
  dropout .5, hidden1024, heads8, SPF rank16/order3, original PGM.
- Call original trainer.get_IEMOCAP_loaders(valid=0.0), original
  SubsetRandomSampler and original global RNG; retain empty validation call
  and original TEST evaluation every epoch. No independent loader Generator.
- Select greatest two-decimal TEST W-F1; ACC breaks ties; earliest exact tie.
  Report re-evaluated chosen checkpoint's unrounded metrics, class metrics,
  confusion matrix, labels, predictions and all 200 epoch scores.
- Save only best.pt and logs/reports per arm; refuse overwrite.
- Record feature pickle/source hashes, device type, software versions,
  dialogue order, and method/cache metadata. Existing arms must use same
  recorded environment and data order as original. If shared source files
  change, use a new output directory and re-establish the baseline.
- Original must be completed first. Gate: absolute deviation from historical
  75.28% at most 0.5 pp (engineering sanity threshold, not statistical proof).
  Compare the full training history, not just peak. Paper reference 75.66%.
- No changes to model.py, train_IEMOCAP.py, original dataset or old results.

## Commands

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-unified-author-protocol
    python -m unittest discover -s tests -p 'test_css_unified_author_protocol.py' -v
    python -u -m scripts.run_css_unified_author_protocol --preflight
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm original --smoke
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm original --acknowledge-test-based-selection
    python -u -m scripts.run_css_unified_author_protocol --summary

First inspect original against historical V12 before running any new arms.
Supported optional arms: hard_margin, history_margin, audio_replace, audio_fusion.
These preserve previous fixed method configurations, not retuned. WavLM uses
existing train/test caches and TRAIN-only normalization, identical encoder
revision. Margin hooks applied only during training after original PGM.
Audio projections differ in dimension and initialization (private RNG);
shared CSS initialization and global RNG stream preserved as intended.
All arms explicitly TEST-selected, including feature comparisons.
Example later command:

    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm hard_margin --acknowledge-test-based-selection

Output: results/css_unified_author_protocol/seed61078/author_test_selected/<arm>/
Smoke uses a separate subdirectory, one train-only epoch, no TEST evaluation.
Server tests/training not executed by the author of this change.
