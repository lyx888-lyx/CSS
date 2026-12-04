# CSS feature screening

Adaptive history weighting did not beat the fixed History Margin. Before
further full CSS runs, compare existing provided feature sets with fixed
linear probes on the 5810 official TRAIN turns only.

Seven inputs: videoText, roberta2, roberta3, roberta4 (1024 each), concatenation
(4096), original audio (1582), frozen WavLM audio (1536). The field names alone
do not establish that these are different layers of the same RoBERTa model.
CSS README attributes the original features to SDT; exact text-encoder fitting
and feature provenance must be established before stronger generalization
claims. Reuse WavLM TRAIN cache with its existing hash checks.

Leave one of Sessions1-4 out in each fold. Fit StandardScaler and L2 logistic
regression (C=1, lbfgs, max_iter=2000) on the other three sessions. No tuning.
Unweighted classification loss. Record each fold, pooled out-of-fold W-F1,
ACC, Macro-F1, class metrics, and aligned predictions. Report convergence
failures. Concatenation changes dimension; this is a screening diagnostic,
not a controlled architecture comparison. Linear separability is not proof
that CSS will benefit. No Session5 feature traversal or evaluation in this
script; the official pickle contains both partitions physically. No new
training weights saved; old results unchanged.

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-feature-probe
    python -m unittest discover -s tests -p 'test_css_feature_probe.py' -v
    python -u -m scripts.run_css_feature_probe --threads 4

Output: results/css_feature_probe/seed61078/summary.json. No overwrite.
Return the printed fold summary before choosing a subsequent unified CSS arm.
This is a lightweight TRAIN-only screen, not a change to the agreed
author-style full CSS reporting protocol. No server execution yet.
