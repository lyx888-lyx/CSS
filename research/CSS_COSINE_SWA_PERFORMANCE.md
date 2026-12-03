# Single-seed CSS performance pilot: late cosine + SWA

Goal: exceed paper-reported IEMOCAP W-F1 75.66%, initially at seed61078.
This is a numerical performance pilot, not an original research contribution.

Previous full-TRAIN constant-LR trajectory: raw 73.08%, EMA 73.67%, SWA
73.85% W-F1 (historical user-run results). Historical author-protocol 75.28%
was selected from TEST every epoch and is not equivalent to fixed final
checkpoints. Session5 is already repeatedly exposed.

This run changes only the learning-rate schedule: Adam lr1e-4 for epochs
1–100, cosine decay to 1e-5 through epoch200. Keep all original PGM/SPF,
features, class weights, dropout, batch32, weight decay1e-5, full 120
TRAIN dialogues and original sampler. Same SWA epoch151–200 arithmetic
average as previous experiment. Primary candidate is SWA, raw final
is a diagnostic comparison, not an alternative chosen on TEST.
Fixed hyperparameters are engineering choices, not validated optima.

No TEST during training. Freeze both states and their SHA256 hashes.
Explicit exploratory evaluation reports both on official Session5
(31 unique dialogues, 1623 utterances); no claim of independent holdout
or reliable superiority from one seed. Do not choose epoch, averaging
range or schedule using this report. A single exploratory score above
75.66% would be a numerical milestone, not sufficient evidence of novelty.

Commands:

    cd /code/CSS
    conda activate cmdpad
    git status --short
    git fetch origin
    git switch experiment/css-cosine-swa-performance
    python -m unittest discover -s tests -p 'test_css_cosine_swa_performance.py' -v
    python -u -m scripts.run_css_cosine_swa_performance --preflight
    python -u -m scripts.run_css_cosine_swa_performance --smoke
    python -u -m scripts.run_css_cosine_swa_performance --train

After freezing, optional explicit numerical evaluation:

    python -u -m scripts.run_css_cosine_swa_performance --evaluate-test-once --acknowledge-prior-test-exposure

Outputs results/css_cosine_swa_performance/seed61078/full/
including history.json, raw_final.pt, swa_final.pt, manifest.json and
official_test_report.json. Does not overwrite prior runs. Server
tests, full training and evaluation have not been executed here.
