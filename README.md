# Conformal causal inference with text covariates

Code for *Leveraging text covariates to sharpen conformal causal inference in randomized trials with missing outcomes*. Algorithm 1 predicts an individual treatment effect given the factual outcome. Algorithm 2 uses baseline information. Both target 90% marginal coverage.

## Run the simulations

Run these commands from the repository root. The main simulation generates its trial participants, outcomes, and text from the included phrase lists. The first encoding run downloads the MiniLM model. To use a local copy, pass `--model PATH` to the encoder.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python encode.py synthetic --replicates 2
.venv/bin/python simulation/run.py main --replicates 2 --workers 2
```

Omit `--replicates 2` from both commands to run all 500 replicates. Each replicate evaluates 1,000 independent test individuals. The main analysis crosses trial size (200 or 500), missingness (30% or 60%), and text informativeness (strong, moderate, or none). Each run writes replicate-level results and a summary to `output/simulation/<study>/`. The main and random-forest runs also produce coverage and length figures for both algorithms.

| Study | Preparation | Run from the repository root |
| --- | --- | --- |
| Random-forest sensitivity | Use the same synthetic MiniLM embeddings as the main analysis. | `.venv/bin/python simulation/run.py forest --workers 4` |
| Brighten semi-synthetic study | Place the prepared Brighten file listed below in `data/`, then run `.venv/bin/python encode.py brighten`. | `.venv/bin/python simulation/run.py brighten --workers 4` |
| Supplementary simulations | Prepare synthetic MiniLM embeddings and the Apple embeddings below. | `.venv/bin/python simulation/run.py supplement --workers 4` |

The supplementary simulations cover nuisance models, arm-specific missingness, MNAR shifts, text representations, and small samples. To prepare the alternative text representation on macOS with Swift and Apple's English sentence embedding installed, run

```sh
mkdir -p cache
swiftc simulation/apple_sentence.swift -o cache/apple_sentence
.venv/bin/python encode.py synthetic --apple-binary cache/apple_sentence
```

## Run the trial applications

Create a local `data/` directory containing the prepared files, with one row per participant. The R analysis reads the cached GPT and Gemini predictions from these files. Prompt templates are in `applications/prompts/`.

| File | Outcome | Inputs for text-based models |
| --- | --- | --- |
| `Brighten data.csv` | Follow-up PHQ-9 severity (1–5) | Reason for downloading the app, three observation predictions per provider, and three severity predictions per arm and provider for each participant |
| `mobile_phone_reminders_full.csv` | Six-month change in adherence | Three adherence predictions per arm and provider and their stored mean |
| `CGM_full.csv` | Time in range at 26 weeks | Baseline conditions and medications, encoded separately, plus three outcome predictions per arm and provider and their stored mean |

The application encoder uses Python 3.14. The analysis uses R 4.6 and `ranger` 0.18.0. From the repository root, run

```sh
python3.14 -m venv .venv-app
.venv-app/bin/python -m pip install -r applications/requirements.txt
.venv-app/bin/python encode.py applications
Rscript -e 'install.packages(c("ranger", "ggplot2", "ragg"), repos="https://cloud.r-project.org")'
Rscript applications/run.R
Rscript applications/performance.R
```

The forest analysis writes Table 2 (`table2.csv`), the Brighten MNAR sensitivity analysis (`table7.csv`), and the prediction-performance figure to `output/applications/forest/`. Table 2 gives factual coverage by treatment arm and mean ITE prediction-set lengths. Brighten factual coverage and Algorithm 1 lengths use respondents. Algorithm 2 lengths use all participants. Brighten intervals are intersected with the feasible ITE range before measuring length.

Each test participant is excluded from fitting, nuisance-model selection, and calibration. The default run uses one random partition and one worker. For the linear-model sensitivity analysis with three random partitions, run `Rscript applications/run.R linear 1 3`. Tables 2 and 7 use the first partition.
