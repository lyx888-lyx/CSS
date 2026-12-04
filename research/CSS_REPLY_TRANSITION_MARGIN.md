# Intervening-speaker transition margin pilot

Retrospective Session5 comparison: History Margin improved changed_after_other
W-F1 by 4.2647 pp and fixed 21/broke 8 predictions, but this is a comparison
of different TEST-selected epochs on an already exposed test set. It is
hypothesis-generating only. Earlier TRAIN-only history masking/association
also supported studying history rivalry, not causal other-speaker influence.

Keep original CSS, fixed history margin .5 and coefficient .1. For every
true emotion change since the last earlier same-speaker turn, define q=1
if at least one valid other-speaker turn intervenes, otherwise q=0.
Two new arms:
- reply_history: binary q sample weights.
- reply_uniform: use batch mean q for all changed anchors.

Both divide by the number of ALL changed anchors. This exactly matches total
sample coefficients on the same batch, not loss magnitude or gradient norm.
No selected anchors yields graph-connected zero auxiliary loss. The original
CSS loss still supervises all valid utterances. No true history label at
inference. No new parameters, no explicit modeling of B's content or causal
effect. A...B...A describes speaker order, not necessarily a direct reply.
No class-specific parameters, no test labels in training, no parameter search.
Keep existing baseline and History Margin reports, unchanged source data,
model.py and train_IEMOCAP.py. Same 200-epoch author protocol and test-selection
caveat. Compare peaks and average epochs51-200, plus subgroup metrics after
training. Independent confirmation is still required.

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-reply-transition-margin
    python -m unittest discover -s tests -p 'test_css_reply_transition_margin.py' -v
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm reply_history --smoke
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm reply_uniform --smoke

After smoke, run in separate terminals:

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm reply_history --acknowledge-test-based-selection
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm reply_uniform --acknowledge-test-based-selection
    python -u -m scripts.run_css_unified_author_protocol --summary

Outputs reuse the unified output root, new per-arm directories only.
No baseline rerun. Tests/server training pending.
