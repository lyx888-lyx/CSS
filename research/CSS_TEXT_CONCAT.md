# Four-block text concatenation pilot

TRAIN-only linear probe results: original text 50.9478, four-block concat
51.4947 pooled W-F1 (+0.5469pp, positive in two of four folds).
Do not assume these four blocks are different layers of one model: the
CSS/SDT feature extraction lineage has not been established. Probe gains
do not establish CSS performance gains.

Two new author-protocol arms, both using the original audio/visual:
- text_concat: concatenate raw provided videoText, roberta2, roberta3,
  roberta4 (1024 each). Replace only the input projection, 4096->1024.
  Copy original projection into first block, initialize other three
  blocks to zero, preserve global RNG. Initial projection is mathematically
  equivalent to original (floating-point rounding may differ).
  Extra blocks learn from gradient updates. Raw input scale retained.
- text_concat_history: same plus fixed History Margin (.5, .1).

Together with saved original and history_margin these form a 2x2 comparison.
No changes to model.py, train_IEMOCAP.py, source data, previous arms or
existing results. No new text encoder extraction. The increased projection
has 3,145,728 additional trainable weights; a gain would not by itself
isolate feature information from increased capacity. Initial PGM gradient
weights can differ because of extra parameters. No new normalization or
hyperparameter search. Results remain exploratory TEST-selected peaks
on previously exposed Session5. Feature concat alone is an engineering
baseline, not a claimed novel research contribution.

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-text-concat
    python -m unittest discover -s tests -p 'test_css_text_concat.py' -v
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm text_concat --smoke
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm text_concat_history --smoke

After both smoke checks, full training in separate terminals:

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm text_concat --acknowledge-test-based-selection
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm text_concat_history --acknowledge-test-based-selection

    python -u -m scripts.run_css_unified_author_protocol --summary

Same output root and baseline checks. No baseline rerun. Existing results
remain unchanged. Tests and GPU training not executed on server at submission.
