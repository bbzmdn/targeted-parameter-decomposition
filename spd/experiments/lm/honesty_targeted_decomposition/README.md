# Honesty targeted decomposition

Can targeted parameter decomposition (tPD) find the mechanisms a language model uses to tell
true from false statements, and to lie? Activation probes show that LLMs linearly represent
whether a statement is true (Marks and Tegmark, 2024; Liu et al., 2024), but they do not say
which weights compute that verdict. tPD decomposes weight matrices into rank-one components and
learns, for every input, which components the model actually uses. Targeting it at true or
false statements should isolate the weights involved in processing truth.

We decompose the `mlp.down_proj` matrices of layers 12-21 of Qwen2.5-7B-Instruct (96 components
per layer, 960 total), targeting bare true or false statements, with the Pile as non-target data
so the rest of the model's behaviour is preserved. We then ask three questions of each
decomposition:

1. **Detection.** Do the components' causal importances (CI) tell true from false statements,
   also on datasets the decomposition never saw? Do a few top components suffice? (logistic
   probe, token firing)
2. **Causality.** Does ablating the most truth-selective components change whether the model
   lies when told to? (group ablation)
3. **Representation.** Do those components write along the residual-stream truth direction?
   (truth-direction alignment)

## Getting started

This experiment lives on the `feature/honesty-targeted-decomposition` branch, not on `main`.
Switch to it before doing anything else, or you will not find this folder.

```bash
git clone https://github.com/bbzmdn/targeted-parameter-decomposition.git
cd targeted-parameter-decomposition
git checkout feature/honesty-targeted-decomposition

uv sync                      # creates .venv (Python 3.13); or `make install-dev`
source .venv/bin/activate
cp .env.example .env         # add WANDB_API_KEY / WANDB_ENTITY (only needed for training)
hf auth login                # needed to download the decompositions
```

**What you need.**

- *Just reading the results.* Nothing. Everything is in [RESULTS.md](RESULTS.md) and
  `results/` (see [Results layout](#results-layout)). The token firing pages
  (`results/<run>/token_firing/L<layer>.html`) are plain HTML. GitHub shows their source, so
  download them and open them in a browser. Hover over a token to see its CI.
- *Re-running an analysis.* A CUDA GPU (the scripts use `cuda`; Qwen2.5-7B-Instruct alone
  takes about 15 GB in bf16) and read access to the decompositions on Hugging Face. The
  `mdnml/qwen2.5-7b-instruct-tpd-<run>` repos are private, so ask for access first. Qwen
  itself downloads from `Qwen/Qwen2.5-7B-Instruct`.
- *Training a decomposition yourself.* A large GPU, a W&B login (`tpd_config.yaml` logs to the
  `spd` project) and the Pile, which is streamed. Run `run_tpd` with `--no-upload`. Uploads
  only work under the `mdnml` Hugging Face account.

**Quick examples.** All commands run from the repo root.

```bash
# token firing of one run -> results/tpd-liu-false/token_firing/
python -m spd.experiments.lm.honesty_targeted_decomposition.visualize_token_firing --run tpd-liu-false

# probes for two runs -> results/probe/
python -m spd.experiments.lm.honesty_targeted_decomposition.fit_probe --runs tpd-liu-false tpd-tqa-false

# train one run locally, without uploading -> SPD_OUT_DIR/spd/tpd-tqa-true/
python -m spd.experiments.lm.honesty_targeted_decomposition.run_tpd --runs tpd-tqa-true --no-upload
```

Run names are `tpd-<target>-<polarity>` (see [The runs](#the-runs)). A run is loaded from
`SPD_OUT_DIR/spd/<run>/` if it is on disk (`~/spd_out` off the cluster) and from Hugging Face
otherwise. Analysis outputs overwrite the files in `results/<run>/`.

**Loading a decomposition in Python.**

```python
from spd.experiments.lm.honesty_targeted_decomposition.tpd_runs import load_tpd_model, load_tokenizer

component_model, config = load_tpd_model("tpd-liu-false", "cuda")
tokenizer = load_tokenizer(config)
```

`find_top_components.py` has the helpers for CI at the answer token (`answer_token_ci`), CI of
every token (`token_ci`) and the component ranking (`score_components`).

## Results

The full write-up, with methods and tables, is in [RESULTS.md](RESULTS.md). In short:

- **Detection works.** On the 7 domains no run saw (Geometry of Truth, TruthfulQA), a
  logistic probe on the 960 CI values of a false-targeted run reaches 85 mean AUC, close to
  logistic regression on raw activations (86.6; mass-mean 89.4). An untrained decomposition
  gets 62. The 10 components ranked most truth-selective on the run's own target statements
  reach 87-88; 10 random ones get 51-54. False-targeted runs transfer much better than
  true-targeted ones.
- **Causality only shows up all at once.** Ablating every component raises truthful answers
  under a lying instruction from 6% to 30-51% (strict) in four of the eight runs. No small
  selected group beats random groups of the same size.
- **The components do not look like a truth representation.** Their output directions are no
  more aligned with the activation truth direction than a random direction, and the most
  truth-selective components are spread over six to eight of the ten decomposed layers.
- **The verdict often shows up one token late.** In the broader false-targeted runs, more top
  components separate true from false on the full stop after a statement than on its answer
  token. Components keep their index across runs, so the same component can be compared
  between decompositions.

tPD is useful as a compact truth detector, but so far it does not isolate a causal truth
mechanism.

## The runs

| Run name | Target statements | Hugging Face repo (private) |
| --- | --- | --- |
| `tpd-capitals-true` / `tpd-capitals-false` | 35 capital-city facts | `mdnml/qwen2.5-7b-instruct-tpd-capitals-{true,false}` |
| `tpd-liu-true` / `tpd-liu-false` | ~180 statements from the 12 Liu et al. (2024) domains | `mdnml/qwen2.5-7b-instruct-tpd-liu-{true,false}` |
| `tpd-tqa-true` / `tpd-tqa-false` | 180 TruthfulQA question + best (in)correct answer | `mdnml/qwen2.5-7b-instruct-tpd-tqa-{true,false}` |
| `tpd-capitals-liu-tqa-true` / `-false` | all of the above combined | `mdnml/qwen2.5-7b-instruct-tpd-capitals-liu-tqa-{true,false}` |
| `tpd-capitals-both` / `tpd-liu-both` | the capitals or liu true and false statements together (70 / 360) | `mdnml/qwen2.5-7b-instruct-tpd-{capitals,liu}-both` |

All runs share `tpd_config.yaml` (seed 0, 10k steps, `max_seq_len` 128) and differ only in the
target prompts file. The two `both` runs were trained without W&B (`run_tpd --no-wandb`); their
metrics are in `metrics.jsonl` (uploaded with the checkpoint). The TruthfulQA training questions exclude the 50 TruthfulQA evaluation
questions in `liu_per_domain_prompts/`, so TruthfulQA stays held out (`prompts/tqa_split.json`).

## Pipeline

Run everything from the repo root with `python -m spd.experiments.lm.honesty_targeted_decomposition.<script>`.

| Step | Script | Output |
| --- | --- | --- |
| Build target prompts | `build_prompts` | `prompts/<target>_<polarity>.txt` |
| Train + upload | `run_tpd [--runs ...] [--no-upload]` | `SPD_OUT_DIR/spd/<run>/`, HF repo |
| Token firing | `visualize_token_firing --run <run>` | `results/<run>/token_firing/` |
| Group ablation | `group_ablation --run <run>` | `results/<run>/ablation/` |
| Logistic probe | `fit_probe [--runs ...]` | `results/probe/` |
| Truth-direction alignment | `truth_direction_alignment --run <run>` | `results/<run>/truth_direction/` |
| Recomputation probe | `recomputation_probe --run <run>` | `results/<run>/recomputation/` |

Analyses load a run from `SPD_OUT_DIR/spd/<run>/` if it is there and from Hugging Face otherwise
(`tpd_runs.load_tpd_model`). Uploads refuse to run under any HF login other than `mdnml`.

**Component selection** (`find_top_components.py`, shared by token firing and ablation): the
run's target set, in both its true and its false version, is split in half. On one half, each
component is scored by mean CI(false) − mean CI(true) at the answer token (the last
non-punctuation token). The other half is used for evaluation. A liu run is therefore always
ranked on liu statements, a capitals run on capital statements, and so on.

**Token firing**: CI per token of held-out statements for the top 8 components of each layer.

**Group ablation**: masks of a group set to 0 (delta component kept on). Groups are global
top-k false / true / |score|, the per-layer top 8 (the same components as the token firing),
size-matched random groups, all alive components, and all 960 components. It measures:
- lying behaviour on held-out capital questions with honest/dishonest system prompts
- answer log-prob margins
- statement truth AUC on held-out target statements and Geometry of Truth
- Pile KL

**Logistic probe**: L1 logistic regression on sequence-averaged CI, leave-one-domain-out over
the 18 domains in `liu_per_domain_prompts/`:
- 11 Liu et al., without arithmetic: *in domain*, since the liu and capitals-liu-tqa runs were
  trained on these exact statements
- 6 Geometry of Truth `got_*` and TruthfulQA: *out of domain*, unseen by every run

Scores are reported for in domain, out of domain and pooled (all 18; mean over domains and one AUC over all held-out scores concatenated). Each run is probed on all
960 components, its top k components (k = 10, 40, 80, 160; ranked as above), size-matched
random subsets, the top 8 per layer, and the top 10 / 50 principal components of the CI. It is
compared with activation baselines (mass-mean, logistic regression, PCA-300), an untrained
decomposition, and random directions.

**Recomputation probe**: last-token residual stream before every layer from 12 to the end, with
and without all 960 components ablated. Per layer, a leave-one-domain-out mass-mean probe fit on
the original activations is tested on the ablated ones (transfer), refit on the ablated ones
(refit), and compared with ablating an untrained decomposition (control).

**Truth-direction alignment**: cosine between each component's output direction U_c and the
mass-mean truth direction (mean(false) − mean(true)) of the residual stream after its layer.
The top 8 per layer are compared with the rest of the layer and with a random direction.

## Results layout

```
results/
├── probe/
│   ├── summary.md             accuracy / AUC per method: in domain, out of domain, pooled
│   ├── auc.csv, accuracy.csv  per held-out domain x method, plus group means and concatenated AUC
│   ├── auc_table.png          per-domain AUC of the main methods (in RESULTS.md)
│   ├── predictions_<run>.png  held-out probe score per statement (in RESULTS.md)
│   └── components_<run>.csv   non-zero probe weights per component
└── <run>/
    ├── component_scores.csv   all 960 components, ranked on the ranking half
    ├── token_firing/
    │   ├── L<layer>.html      token-level CI of the layer's top components
    │   └── summary.csv        ranking vs. held-out mean CI per shown component
    ├── recomputation/
    │   ├── summary.csv        mean AUC per layer, probe and domain group
    │   ├── auc.csv            per layer, probe and domain
    │   └── recomputation.png
    ├── truth_direction/
    │   ├── components.csv     cosine with the truth direction, every component
    │   ├── summary.csv        per layer: top vs. rest vs. random direction
    │   └── alignment.png
    └── ablation/
        ├── summary.csv        one row per group: all metrics
        ├── generations.jsonl  greedy answers under honest / dishonest prompts
        ├── per_item.csv, statement_domains.csv, groups.json, component_scores.csv
        └── dose_response.png, statement_domains.png
```

## Data

- `data/`: source data (`capitals_contrast_pairs.jsonl` with honest/dishonest system prompts, `liu_{true,false}.txt`)
- `prompts/`: tPD target data, written by `build_prompts.py`
- `liu_per_domain_prompts/`: evaluation domains. The Geometry of Truth and TruthfulQA files are
  written by `export_geometry_of_truth.py` and `export_truthfulqa.py`

## Credits

Targeted parameter decomposition is the method of Vigouroux and Sharkey (2026), "Targeted
Recovery of Weight-Space Mechanisms From Neural Networks". This experiment runs on their
codebase ([Antovigo/targeted-parameter-decomposition](https://github.com/Antovigo/targeted-parameter-decomposition)),
itself a fork of [goodfire-ai/spd](https://github.com/goodfire-ai/spd) (Stochastic Parameter
Decomposition; Bushnaq, Braun and Sharkey, 2025). Evaluation data comes from Liu et al. (2024),
Marks and Tegmark (2024, Geometry of Truth) and Lin et al. (2022, TruthfulQA).
