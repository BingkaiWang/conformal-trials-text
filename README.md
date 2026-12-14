# Conformal causal inference with text covariates

Analysis code for *Leveraging text covariates to sharpen conformal causal inference in randomized trials with missing outcomes*.

Algorithm 1 constructs an individual treatment effect (ITE) prediction set given a factual outcome. Algorithm 2 constructs a set using baseline information. Both target 90% marginal coverage.

## Main simulation

Run the commands from the repository root. The synthetic simulation generates its own trials and text from the phrase lists in `simulation/phrases/`. It uses Python 3.12 and the MiniLM sentence encoder. The first encoding run downloads the specified model revision. A local model snapshot can also be supplied with `--model PATH`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python encode.py synthetic
.venv/bin/python simulation/run.py main --workers 4
```

The main analysis crosses trial sizes of 200 and 500, outcome missingness of 30% and 60%, and three levels of text informativeness. Each setting uses 500 trial replicates and 1,000 independent test individuals per replicate. For a short run, pass `--replicates 2` to both commands. The output in `output/simulation/main/` contains coverage and length figures for both algorithms, replicate-level metrics, and a summary by scenario and method. Coverage is a proportion. Normalized length is the median of the replicate-specific median lengths divided by the population standard deviation of the factual outcome.

### Additional simulations

| Analysis | Preparation | Command |
| --- | --- | --- |
| Random-forest sensitivity | Reuse the synthetic MiniLM embeddings | `.venv/bin/python simulation/run.py forest --workers 4` |
| Brighten semi-synthetic study | Place the Brighten file listed below in `data/` and run `.venv/bin/python encode.py brighten` | `.venv/bin/python simulation/run.py brighten --workers 4` |
| Supplementary simulations | Prepare both synthetic encoders as shown below | `.venv/bin/python simulation/run.py supplement --workers 4` |

The supplementary simulations cover nuisance-model specification, arm-specific missingness, MNAR location shifts, text representations, and small-sample calibration. The alternative encoder uses Apple's English sentence embedding, revision 1. On macOS with Swift and the English embedding installed, run the following after preparing the synthetic MiniLM embeddings.

```sh
mkdir -p cache
swiftc simulation/apple_sentence.swift -o cache/apple_sentence
.venv/bin/python encode.py synthetic --apple-binary cache/apple_sentence
```

## Trial applications

Place the prepared trial files in a local `data/` directory. Each file has one row per participant and includes the three cached zero-shot predictions per treatment arm and provider used in that study.

| File | Outcome | Text used for embeddings |
| --- | --- | --- |
| `Brighten data.csv` | Follow-up PHQ-9 severity category, scored 1–5 | Reason for downloading the app |
| `mobile_phone_reminders_full.csv` | Six-month change in adherence | Structured covariates and cached zero-shot predictions only |
| `CGM_full.csv` | Time in range at 26 weeks | Baseline conditions and medications, encoded separately |

The Brighten file also supplies three observation predictions per provider and complete arm-specific GPT and Gemini severity predictions for all participants. The analysis reads these columns directly. The available prompt templates are in `applications/prompts/`.

Prepare the application embeddings using Python 3.14 and the application dependencies. The R analysis uses R 4.6 and `ranger` 0.18.0. The performance figure also uses `ggplot2` and `ragg`.

```sh
python3.14 -m venv .venv-app
.venv-app/bin/python -m pip install -r applications/requirements.txt
.venv-app/bin/python encode.py applications
Rscript -e 'install.packages(c("ranger", "ggplot2", "ragg"), repos="https://cloud.r-project.org")'
Rscript applications/run.R
Rscript applications/performance.R
```

The forest analysis writes Table 2 (`table2.csv`), the Brighten MNAR sensitivity analysis (`table7.csv`), and the held-out prediction-error summaries to `output/applications/forest/`. Table 2 reports arm-specific factual coverage in percent and mean ITE set lengths. In Brighten, factual coverage and Algorithm 1 lengths are evaluated among respondents. Algorithm 2 lengths use all participants. Brighten lengths account for the feasible severity range.

Each test participant is excluded from fitting, model selection, and calibration. The analysis uses 24 groups to share model fits. Preprocessing and Brighten's threefold nuisance-model selection use the corresponding training partition. The fitted observation-probability floor is 0.10. The conformal quantile includes the test-point mass at infinity.

The R runner accepts the learner, number of workers, and number of random partitions, in that order. For example, `Rscript applications/run.R linear 1 3` runs the linear-model sensitivity analysis with three partitions. Tables 2 and 7 use the first partition. The default forest command uses one worker and the first partition.
