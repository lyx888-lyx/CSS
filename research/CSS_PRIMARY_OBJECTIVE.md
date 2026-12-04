# Primary fused objective ablation

Frozen TRAIN-only gradient audit: whole-network stable CE vs weighted
History Margin cosine mean +.3326 (1/16 negative); changed CE vs margin
+.8046 (0/16 negative). This does not establish a pervasive gradient
conflict, and is not the actual training PGM/Adam update. Do not implement
gradient projection based solely on that evidence.

New engineering diagnostic: the original PGM balances fused NLL, summed
unimodal NLL and summed KL using normalized gradients on shared parameters,
then weights the original losses. Test whether emphasizing the fused
classification objective helps the final fused classifier.

Two arms, unchanged model, original features, seed61078 and 200 epochs:
- pgm_fused_priority: beta = 0.5*alpha + 0.5*[1,0,0], where alpha is the
  original PGM simplex solution. Fused coefficient >=0.5. Train with
  sum(beta_i*loss_i).
- fused_only: train with original fused NLL alone. Auxiliary heads are
  disconnected from the final loss; their weights need not update.
  Still calculate original PGM weights for instrumentation.

Training-local PGM wrapper is restored even on exceptions; evaluation
remains original. No changes to model.py, train_IEMOCAP.py or data.
Log per-batch mean original/effective alpha and task losses each epoch.
This changes actual objective scale and gradient composition, not merely
one isolated gradient direction. The half-mix is a prespecified engineering
choice, not an optimum. Neither method is claimed as novel cross-speaker
emotion modeling. No hyperparameter sweep or joint History Margin arm yet.

Use the historical author-style TEST-selected benchmark for comparability.
Session5 is previously exposed and used in method selection; independent
evaluation remains necessary. Do not claim a causal explanation from a
single fixed-seed improvement. No GPU/server execution yet.

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-primary-objective
    python -m unittest discover -s tests -p 'test_css_primary_objective.py' -v
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm pgm_fused_priority --smoke
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm fused_only --smoke

After smoke, run separately:

    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_unified_author_protocol --arm pgm_fused_priority --acknowledge-test-based-selection
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_unified_author_protocol --arm fused_only --acknowledge-test-based-selection
    python -u -m scripts.run_css_unified_author_protocol --summary

Existing output root and baseline report reused; no overwrite.
