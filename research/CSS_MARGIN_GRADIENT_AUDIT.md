# Frozen margin-gradient diagnostic

After repeated weighting/feature/averaging failures, diagnose whether gradients
of the fixed History Margin are opposed to stable-sample classification gradients.
Use existing four frozen original CSS checkpoints from TRAIN-only leave-one-
session-out epoch200 runs, with each held-out session used only for diagnosis.
No Session5 traversal/inference, no optimizer step or new trained weights.

Compare weighted fused CE for stable anchors, weighted fused CE for changed
anchors, and original 0.1 * history margin. Compute gradients via autograd.grad
on all trainable parameters; report all, fused head, SPF and remaining parameters
separately. Negative dot product implies local first-order conflict for that pair
under a simple gradient step. Report cosine, norm ratios and nonzero denominators.
This is NOT the actual PGM + Adam update: eval mode, fixed epoch200, smaller
batch size (8 vs 32), no dropout, auxiliary versus fused CE only. No causal claim
or performance guarantee. Check checkpoint hashes and held-out label order;
report prediction agreement with original OOF evaluation (batch padding differs).
Only use this diagnostic to decide whether gradient protection merits a pilot.
If gradients are mostly aligned or nearly zero, do not infer a conflict mechanism.
If old checkpoints were deleted, report that blocker rather than retrain all four.

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-margin-gradient-audit
    python -m unittest discover -s tests -p 'test_css_margin_gradient_audit.py' -v
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_margin_gradient_audit

Output: results/css_margin_gradient_audit/seed61078/summary.json.
Requires prior four OOF checkpoints/reports under
results/css_session_confusion_stability/seed61078. No overwrites or training.
Tests and GPU execution not verified on server at submission.
