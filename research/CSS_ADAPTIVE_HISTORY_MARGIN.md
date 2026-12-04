# Adaptive history-rival weighting (AHTM pilot)

This round preserves fixed History Margin's anchors, history rival, margin
0.5 and auxiliary coefficient 0.1. It changes only detached sample weighting.
For each valid true emotion transition relative to the last earlier turn of
the same speaker, let h be the old label and y the current label, and z the
fused logits. Define r = exp(z_h - max_{c != y} z_c) in (0,1], and
w = 0.25 + 0.75 r. Use detached r and w in the training-only objective
mean(w * relu(0.5 + z_h - z_y)). No TEST statistics or class-specific rules
enter this formula. The weights are at most 1, so this is a targeted
attenuation of the original history constraint, not adaptive margin size.
The floor is an engineering choice, not a tuned optimum.

Two new arms:
- adaptive_history: per-anchor weights as above.
- uniform_history: replace all per-anchor weights by their mean in that
  batch. This controls for average loss coefficient at identical logits,
  but does not guarantee matching loss magnitude or gradient norm during
  different training trajectories.

Compare with existing original, hard_margin and history_margin reports.
No change to original model, trainer, data order, initialization, sampler,
training budget, or existing arm behavior. No extra inference inputs or
parameters. Ground-truth history is used only to construct TRAIN loss.
The score ratio measures current rival salience, not causal historical
interference. Neither arm explicitly models the other speaker's response.
No claim of literature novelty or independent generalization is made.
Both new arms use the same historical author-style TEST peak selection,
with previously exposed Session5; later independent validation is needed.
Do not fit parameters to individual Session5 confusion cells.

## Run

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-adaptive-history-margin
    python -m unittest discover -s tests -p 'test_css_adaptive_history_margin.py' -v
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm adaptive_history --smoke
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm uniform_history --smoke

Run these two full arms in separate terminals after smoke succeeds:

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm adaptive_history --acknowledge-test-based-selection
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm uniform_history --acknowledge-test-based-selection
    python -u -m scripts.run_css_unified_author_protocol --summary

Existing baseline/report paths are reused, no original rerun. Existing
environment/ordering checks and refusal to overwrite are retained. History
records weight_sum, rival_ratio_sum, unweighted_hinge_sum, changed,
violations and old_is_hardest per epoch. Divide sums by changed count to
inspect anchor-level means. Evaluate peaks, epochs51-200 means, ACC, Macro-F1
and whether adaptive beats the uniform control, not only paper's 75.66.
No actual server tests executed at submission.
