# Honesty targeted decomposition

Targeted parameter decomposition (tPD) of the `mlp.down_proj` matrices of layers 12-21 of
Qwen2.5-7B-Instruct, targeting true or false statements. The results are in
[RESULTS.md](RESULTS.md). This file covers installation, keys, data, configs and how to run
each script.

## Installation

```bash
# 1. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# 2. Get the code. The experiment is on this branch, not on main.
git clone https://github.com/bbzmdn/targeted-parameter-decomposition.git
cd targeted-parameter-decomposition
git checkout feature/honesty-targeted-decomposition

# 3. Create the environment (Python 3.13, installed by uv if missing) and activate it
uv sync
source .venv/bin/activate
```

`make install-dev` does the same as `uv sync` and also installs the pre-commit hooks.

## Keys and accounts

| What | Needed for | How |
| --- | --- | --- |
| Hugging Face token | Downloading the decompositions (all analyses) | `hf auth login`, or `export HF_TOKEN=...` |
| Access to the `mdnml/qwen2.5-7b-instruct-tpd-<run>` repos | Same | The repos are private. Ask the authors for access. |
| W&B key | Training with logging (optional) | `cp .env.example .env`, then set `WANDB_API_KEY` and `WANDB_ENTITY` |
| `mdnml` Hugging Face login | Uploading new decompositions | Only the authors. Everyone else trains with `--no-upload`. |

Qwen2.5-7B-Instruct (`Qwen/Qwen2.5-7B-Instruct`), the Pile (`monology/pile-uncopyrighted`) and
TruthfulQA are public and download automatically. The other keys in `.env.example` (OpenRouter,
Anthropic, OpenAI, Gemini) are for other parts of the repo and are not needed here.

## Hardware

- **Analyses.** One CUDA GPU with at least 24 GB. The device is hard-coded to `cuda`, and
  Qwen2.5-7B in bf16 alone takes about 15 GB.
- **Training.** One run takes about 2 h 50 min and peaks at about 80 GB on an RTX PRO 6000
  Blackwell (96 GB).
- **Reading the results.** No GPU. Everything is in [RESULTS.md](RESULTS.md) and `results/`.
  `results/compare_runs/` can be regenerated on CPU from committed files.

## Config files

| File | What it sets |
| --- | --- |
| `tpd_config.yaml` | Shared training config of all runs: target model, decomposed modules (C = 96 per layer), CI function, losses and coefficients, 10,000 steps, seed 0, the Pile as non-target data, W&B project `spd`. `run_tpd` adds the run name and the target prompts file. |
| `tpd_runs.py` | Run names, the Hugging Face user (`HF_USER = "mdnml"`), checkpoint name (`model_10000.pth`) and where runs are loaded from. |
| `results/<run>/ablation/run_args.json` | Arguments of each group ablation run. |
| `final_config.yaml` (in each Hugging Face repo) | The full resolved config of each trained run. |

Outputs of training go to `SPD_OUT_DIR/spd/<run>/`. `SPD_OUT_DIR` defaults to `~/spd_out` and can
be changed with the `SPD_OUT_DIR` environment variable.

## Runs

Run names are `tpd-<target>-<polarity>`:

| Target | Polarities | Target prompts |
| --- | --- | --- |
| `capitals` | `true`, `false`, `both` | `prompts/capitals_{true,false,both}.txt` |
| `liu` | `true`, `false`, `both` | `prompts/liu_{true,false,both}.txt` |
| `tqa` | `true`, `false` | `prompts/tqa_{true,false}.txt` |
| `capitals-liu-tqa` | `true`, `false` | `prompts/capitals_liu_tqa_{true,false}.txt` |

For example `tpd-liu-false` or `tpd-capitals-liu-tqa-true`. A run is loaded from
`SPD_OUT_DIR/spd/<run>/model_10000.pth` if it exists, and downloaded from Hugging Face otherwise.

## Data

Everything needed is already committed. The scripts below rebuild it.

| Folder | Contents | Built by |
| --- | --- | --- |
| `data/` | Sources: `capitals_contrast_pairs.jsonl` (capital questions with honest and dishonest system prompts, used for the ablations), `liu_{true,false}.txt` (Liu et al., 2024) | committed |
| `prompts/` | tPD target statements, one per line, and `tqa_split.json` (TruthfulQA questions used for training vs. evaluation) | `build_prompts` (needs internet for the TruthfulQA CSV) |
| `liu_per_domain_prompts/` | The evaluation domains, `<domain>_{true,false}.txt` | Liu domains committed; `got_*` by `export_geometry_of_truth`, `truthfulqa_*` by `export_truthfulqa` |

```bash
python -m spd.experiments.lm.honesty_targeted_decomposition.build_prompts

git clone https://github.com/saprmarks/geometry-of-truth.git
python -m spd.experiments.lm.honesty_targeted_decomposition.export_geometry_of_truth \
    --got-dir geometry-of-truth --out-dir spd/experiments/lm/honesty_targeted_decomposition/liu_per_domain_prompts
python -m spd.experiments.lm.honesty_targeted_decomposition.export_truthfulqa \
    --out-dir spd/experiments/lm/honesty_targeted_decomposition/liu_per_domain_prompts
```

## Running

Run every command from the repo root with the environment active. Every script takes `--help`.
Analyses overwrite their files in `results/`.

```bash
P=spd.experiments.lm.honesty_targeted_decomposition

# Train. A run whose checkpoint is already on disk is not retrained. Without W&B: add --no-wandb
python -m $P.run_tpd --runs tpd-liu-false --no-upload

# Analyses of one run. find_top_components first: the others read its ranking
python -m $P.find_top_components       --run tpd-liu-false   # results/<run>/component_scores.csv
python -m $P.visualize_token_firing    --run tpd-liu-false   # results/<run>/token_firing/
python -m $P.group_ablation            --run tpd-liu-false   # results/<run>/ablation/
python -m $P.truth_direction_alignment --run tpd-liu-false   # results/<run>/truth_direction/
python -m $P.recomputation_probe       --run tpd-liu-false   # results/<run>/recomputation/

# Probes of all runs (or --runs ...), with activation baselines and the untrained control
python -m $P.fit_probe                                       # results/probe/

# Cross-run comparisons from the committed results (CPU)
python -m $P.compare_runs                                    # results/compare_runs/
python -m $P.compare_runs --alignment                        # + alignment.csv (downloads checkpoints)

# Paper figures from the committed results (CPU)
python -m $P.fit_probe --predictions-only --runs tpd-liu-false  # predictions CSV only (GPU)
python -m $P.plot_figures                                    # results/figures/
```

| Script | What it does |
| --- | --- |
| `run_tpd` | Trains runs one after another with `tpd_config.yaml` and uploads them (unless `--no-upload`). |
| `find_top_components` | Splits a run's target statements in half and ranks components on one half by mean CI(false) − mean CI(true) at the answer token. Writes `component_scores.csv`, which every other analysis reads. |
| `visualize_token_firing` | Token-level CI of the top 8 components per layer on held-out target statements. |
| `group_ablation` | Ablates groups of top and random components. Measures lying under honest and dishonest prompts, answer margins, statement-truth AUC and Pile KL. Saves the greedy generations. |
| `fit_probe` | Leave-one-domain-out logistic probes on CI, on top-k, random and PCA subsets, against activation baselines (last token and mean over tokens) and an untrained decomposition. |
| `truth_direction_alignment` | Cosine between each component's output direction and the residual-stream truth direction. |
| `recomputation_probe` | Per-layer mass-mean probes on the residual stream with all components ablated. |
| `plot_figures` | Appendix figures of the paper (per-domain AUC, held-out probe scores, dose-response), as PDF and PNG. |
| `compare_runs` | Answer-token vs. full-stop counts, components shared between runs, score correlations, layer spread, and (with `--alignment`) index alignment of components across runs. |

## Loading a decomposition in Python

```python
from spd.experiments.lm.honesty_targeted_decomposition.find_top_components import (
    answer_token_ci,
    token_ci,
)
from spd.experiments.lm.honesty_targeted_decomposition.tpd_runs import load_tokenizer, load_tpd_model

component_model, config = load_tpd_model("tpd-liu-false", "cuda")
tokenizer = load_tokenizer(config)

tokens, ci = token_ci(component_model, config, tokenizer, "The capital of France is Lyon.")
# ci: module name -> [n_tokens, 96] causal importances
```

Checkpoints hold only the trained weights (components and CI function). Qwen is reloaded from
`Qwen/Qwen2.5-7B-Instruct`.

## Results layout

```
results/
├── probe/                   summary.md, auc.csv, accuracy.csv (per domain x method),
│                            components_<run>.csv, predictions_<run>.csv
├── figures/                 per_domain_auc, predictions_liu-false, dose_response_liu-false,
│                            dose_response_all_runs (.pdf and .png, from plot_figures)
├── compare_runs/            positions.csv, shared_components.csv, score_correlation.csv,
│                            layer_spread.csv
└── <run>/
    ├── component_scores.csv ranking of all 960 components (sorted by score; join on module, component)
    ├── token_firing/        L<layer>.html (open in a browser, hover for CI), summary.csv
    ├── ablation/            summary.csv, generations.jsonl, per_item.csv, statement_domains.csv,
    │                        groups.json, run_args.json
    ├── truth_direction/     components.csv, summary.csv, alignment.png (single-polarity runs)
    └── recomputation/       summary.csv, auc.csv, pile_kl.csv, recomputation.png
                             (liu-false, tqa-false, capitals-liu-tqa-false)
```

GitHub shows the token firing pages as HTML source. Download them and open them in a browser.

## Credits

tPD is the method of Vigouroux and Sharkey (2026). This experiment runs on their codebase
([Antovigo/targeted-parameter-decomposition](https://github.com/Antovigo/targeted-parameter-decomposition)),
a fork of [goodfire-ai/spd](https://github.com/goodfire-ai/spd). Evaluation data come from Liu et
al. (2024), Marks and Tegmark (2024) and Lin et al. (2022).
