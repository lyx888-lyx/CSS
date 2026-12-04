# Frozen WavLM Base+ acoustic features: single-seed CSS performance pilot

Source: https://huggingface.co/microsoft/wavlm-base-plus
Official self-supervised Base+ encoder, model card reports Libri-Light,
GigaSpeech and VoxPopuli (94k hours); not an IEMOCAP emotion fine-tuned model.
Extract each entire utterance at 16 kHz mono, no padding/batching/truncation,
last hidden layer temporal mean + population std = 1536 float32 features.
This is a fixed engineering choice, not an established optimal pooling.
Record resolved Hugging Face commit, model/config/processor hashes and
software versions. No label input to encoder. No encoder fine-tuning.
Read the official train/dev EMART JSON rows only for CSS train ID/label/path
alignment. CSS and EMART numeric class orders differ, compare by names.
Never overwrite the source pickle, audio or previous results.

Three arms:
- baseline: existing original CSS Ses04 development report 67.7213%, epoch185.
- audio_replace: 1536-dimensional WavLM audio replaces old 1582-d audio.
- audio_fusion: original 1582-d + 1536-d WavLM = 3118-d audio.

WavLM features standardized dimension-wise using only the actual fitting
training dialogue indices; std floor 1e-3. Validation and test use training
statistics; original audio remains untouched. CSS original model initialized
first, only audio input Conv1d replaced using private RNG in new arms.
All other initial parameters and original CSS/PGM/SPF unchanged. Different
audio projection dimensions mean parameter counts are not perfectly matched;
performance comparison is a feature upgrade, not proof of architecture novelty.

Same seed61078, Adam 1e-4 wd1e-5, batch32, max200 epochs, validate every 5.
Dev: Ses01–03 train, Ses04 valid. Reuse baseline report.
No dev checkpoints. Full refit only if a new arm wins, train baseline and
winner on Ses01–04 using each VALID-selected epoch. Cache hash locked.
Full refit has more optimizer updates per epoch than dev; approximate transfer
of selected training length. Extract Ses05 only after full frozen manifest
and checkpoint hashes verified, use identical encoder revision/config/version.
Then explicit exploratory TEST comparison (previously exposed Ses05).
No repeated TEST-based hyperparameter selection. Paper target >75.66%.
Single-seed gain alone does not demonstrate independent confirmation.

## Execution

Keep CSS training environment cmdpad unchanged. Use separate extraction env.
If needed, Python 3.10, torch 2.6.0 CUDA12.4, transformers 4.51.3,
numpy 1.26.4, scipy 1.13.1. Official encoder uses pytorch_model.bin;
torch 2.6 supports modern safe weights loading requirements.
Model download requires Hugging Face connectivity or trusted cached revision.
Model files ~378 MB; train feature array ~35.7 MB, test ~10 MB.
Dependencies/cache may require several GB.

    cd /code/CSS
    git status --short
    git fetch origin
    git switch experiment/css-wavlm-audio
    conda activate cmdpad
    python -m scripts.extract_css_wavlm_audio --preflight

    # Separate encoder environment (create only once)
    conda create -n css_wavlm python=3.10 -y
    conda activate css_wavlm
    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    python -m pip install numpy==1.26.4 scipy==1.13.1 transformers==4.51.3 -i https://mirrors.aliyun.com/pypi/simple/
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.extract_css_wavlm_audio --smoke
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.extract_css_wavlm_audio --extract-train

    conda activate cmdpad
    python -m unittest discover -s tests -p 'test_css_wavlm_audio.py' -v
    python -u -m scripts.run_css_wavlm_audio --preflight
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_wavlm_audio --smoke
    # Train two arms concurrently on separate GPUs if desired
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_wavlm_audio --dev audio_replace
    CUDA_VISIBLE_DEVICES=1 python -u -m scripts.run_css_wavlm_audio --dev audio_fusion
    python -u -m scripts.run_css_wavlm_audio --select

Only if new arm wins:
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_wavlm_audio --refit
    conda activate css_wavlm
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.extract_css_wavlm_audio --extract-test
    conda activate cmdpad
    CUDA_VISIBLE_DEVICES=0 python -u -m scripts.run_css_wavlm_audio --evaluate-test-once --acknowledge-prior-test-exposure

Outputs results/css_wavlm_audio/; keep previous baseline report at
results/css_regularization_mixup/seed61078/dev/baseline/report.json.
The code and unit tests are submitted but not executed on the user's server.
