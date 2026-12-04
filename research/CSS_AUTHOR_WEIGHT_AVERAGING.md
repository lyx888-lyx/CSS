# Author-protocol weight averaging replay

Previous fixed-epoch EMA/SWA produced modest gains; not yet verified on
the restored author-style trajectories. Text concat and adaptive history
failed to improve peak. Keep original features and original model.

Replay two existing 200-epoch trajectories: original and history_margin
(seed61078, original Adam and loaders, original empty validation and raw
TEST calls). Keep history margin .5 and .1 exactly as previously used.
Verify six raw fields each epoch against the existing unified history
(epoch, train_loss, train_acc, train_wf1, test_acc, test_wf1).
Stop if any mismatch. This checks metrics, not bitwise weight identity.

Track end-of-epoch EMA from epoch100 inclusive, decay .90, and SWA from
epoch151 inclusive. Existing settings reused, no interval search.
Additional average evaluation temporarily loads weights in place, restores
raw parameters/buffers and RNG (torch CPU/GPU, NumPy, Python). No change
to optimizer updates, no test score feeds into averaging or training.
Use original inference evaluator. No new parameters or backbone changes.

For each base and each average method, report maximum TEST W-F1 within
its fixed eligible epochs (101 EMA, 50 SWA), ACC tie break, per-class
metrics, matched-window raw mean and peak, average mean, and all-200
raw reference peak. These candidates are additional to the 200 raw
evaluations, not a strictly equal total selection budget. Session5 is
previously exposed and repeatedly used for model selection. Treat as
exploratory author-style peaks, not independent generalization. No claim
of novelty or guaranteed performance improvement. Averaging is a
training/inference engineering technique. Existing reports untouched.

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-author-weight-averaging
    python -m unittest discover -s tests -p 'test_css_author_weight_averaging.py' -v
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_author_weight_averaging --base original --smoke
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_author_weight_averaging --base history_margin --smoke

After smoke, separate terminals (use same GPU type and environment as reference):

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_author_weight_averaging --base original --acknowledge-test-based-selection
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_author_weight_averaging --base history_margin --acknowledge-test-based-selection
    python -u -m scripts.run_css_author_weight_averaging --summary

Output results/css_author_weight_averaging/seed61078/full/<base>/
with ema_best.pt, swa_best.pt, history.json, report.json.
No original best weight required for replay; reference reports and histories
required. Refuse overwrite. Smoke uses separate directory and exercises
shadow restoration at epoch1, no TEST. Actual server tests/training pending.
