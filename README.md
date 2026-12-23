# When should an AI study assistant pause for a source check?

We tested whether confidence can help choose which multiple-choice answers to show a student. A pause sends a question for review. It leaves the model's answer unchanged.

[Executed notebook](mmlu_extension_20261127/MMLU_Selective_QA_Lab_EN.ipynb) · [Protocol](mmlu_extension_20261127/protocol.json) · [Data audit](results/audit.json) · [System audit](results/audit/policy_confusion.csv)

## Findings

We scored 13,797 held-out MMLU questions. At the same budget of 6,898 released answers, the primary Qwen3-VL-8B experiment gave the following results with the original prompt and option order. Lower error among released answers is better.

| Selection rule | Error among released answers | Queries per question |
|---|---:|---:|
| Random subset, expected | 26.46% | 1 |
| Raw confidence | 6.23% | 1 |
| Monotone calibration | 6.23% | 1 |
| Logistic predictor with option permutation | 6.09% | 2 |

The extra query saved 10 errors in this sample. The [paired 95% bootstrap interval](results/main/paired_intervals.csv) for the reduction includes zero. Calibration changes the probability scale while preserving the ranking. We would start with the cheaper one-query rule.

![Risk by fraction released across three models](results/main/risk_coverage.png)

A separate policy fixed its cutoff on the decision split. Qwen released 7,309 answers, including 530 reference mismatches, and paused 6,488. [Subject results](results/audit/subject_policy_metrics.csv) show how this average can hide variation. Human review outcomes, student learning, demographic fairness and free-form factuality remain unmeasured.

## Reproduce the analysis on CPU

Use Linux with Python 3.10, several GB of free disk space and access to Hugging Face. From the repository root run

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python reproduce.py
```

For offline data access use `python reproduce.py --raw-dir /path/to/raw` with the exact README.md, dev.parquet, validation.parquet and test.parquet listed in the [download manifest](results/manifest.json). The manifest supplies URLs and hashes. Run with assertions enabled.

Each invocation creates `runs/<timestamp>/`. It checks the data, reconstructs the original score files from [compressed numeric records](scores), verifies their SHA-256 hashes, fits the predictors, checks the metrics against four archived tables and runs the system audit. Open the notebook in the new run's `mmlu_extension_20261127/` directory to execute the cells with that environment. The repository copy includes outputs for reading.

To repeat the exploratory comparisons, substitute the run directory printed above in the following command.

```bash
python supplement.py runs/YOUR_RUN_DIRECTORY
```

The supplemental analysis checks the archived input hashes and requires byte-identical input tables. Use the pinned environment. Only the run path and pointer digest change in the working copy. The [supplemental results](results/sensitivity) reuse the test questions and are exploratory.

## Data and design

[Hendrycks et al., MMLU](https://github.com/hendrycks/test) via [cais/mmlu](https://huggingface.co/datasets/cais/mmlu/tree/c30699e8356da336a370243923dbaf21066bb9fe), MIT according to the pinned card. The cleaning script checks options and excludes duplicate question groups. Of 15,858 rows, 298 were excluded. We reserved 277 dev questions for checks, split validation into 743 calibration and 743 decision questions, and retained 13,797 test questions. Seed 20261117. Each question stays in one partition across prompt and order changes.

Qwen3-VL-8B, LLaVA-1.5-7B and InternVL3.5-8B used text only. Two prompts and two option orders produced 183,396 score records. Supervised training applies to the small correctness predictors. The base models remain frozen. The [review workflow](system_audit_20261203/review_workflow.py) supports human checks. Reviewers should inspect the evidence and record disagreements before making any claims about corrected answers.

## Optional GPU inference and provenance

The CPU replay uses archived outputs. To score from scratch, use a separate checkout and GPU environment with requirements-gpu.txt, download authorized checkpoints matching the manifests and set their paths in configs/models.json and the InternVL branch of infer.py. Review the checkpoint code and applicable licenses before use. Use the CPU environment for prepare_data.py in mmlu_extension_20261127. Switch to the GPU environment for `python infer.py --model MODEL --gpu 0` for each model ID in protocol.json. Return to the CPU environment for analyze.py and verify.py. Hardware and library differences may change scores.

STUDY_LOCK.json describes the original experiment. The public edition replaces machine-specific model paths, omits authoring scripts and student IDs, and preserves the original score hashes. Recreated time-stamped metadata will differ. The raw dataset and weights are external. OpenAI Codex assisted with code, analysis, documentation and packaging. Automated checks do not establish independent human review.
