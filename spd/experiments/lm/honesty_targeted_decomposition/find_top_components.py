"""Rank a run's components on its own target statements.

python -m spd.experiments.lm.honesty_targeted_decomposition.find_top_components --run tpd-liu-false

Writes results/<run>/component_scores.csv. Token firing, group ablation, truth-direction alignment
and the top-k probes all read this file, so every analysis uses the same ranking.
"""

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from spd.configs import Config, LMTaskConfig
from spd.experiments.lm.honesty_targeted_decomposition.tpd_runs import (
    POLARITIES,
    RUN_NAMES,
    Statements,
    load_tokenizer,
    load_tpd_model,
    results_dir,
    target_statements,
)
from spd.models.component_model import ComponentModel
from spd.utils.general_utils import bf16_autocast

SPLIT_SEED = 0
RANK_FRAC = 0.5
TOP_K_PER_LAYER = 8
PUNCT = {".", ",", "!", "?"}

ComponentKey = tuple[str, int]  # (module name, component index)


@dataclass
class TargetSplit:
    rank: Statements  # used to select components
    held_out: Statements  # used to evaluate them


@dataclass
class ComponentScores:
    keys: list[ComponentKey]
    mean_ci_true: np.ndarray  # [n_components] mean answer-token CI on true statements
    mean_ci_false: np.ndarray
    scores: np.ndarray  # mean_ci_false - mean_ci_true; > 0: fires more on false statements
    alive: np.ndarray  # [n_components] bool
    ranking: np.ndarray  # [n_components] indices into keys, largest |score| first


def split_target_statements(name: str) -> TargetSplit:
    """Seeded split of each polarity. Equal-length (paired) lists get the same permutation."""
    rank: Statements = {}
    held_out: Statements = {}
    for polarity, lines in target_statements(name).items():
        order = list(range(len(lines)))
        random.Random(SPLIT_SEED).shuffle(order)
        n_rank = round(RANK_FRAC * len(lines))
        rank[polarity] = [lines[i] for i in sorted(order[:n_rank])]
        held_out[polarity] = [lines[i] for i in sorted(order[n_rank:])]
    return TargetSplit(rank, held_out)


@torch.no_grad()
def token_ci(
    component_model: ComponentModel, config: Config, tokenizer: PreTrainedTokenizerBase, text: str
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Tokens of `text` and the CI of every component at every token: {module: [seq, C]}."""
    ids = torch.tensor([tokenizer.encode(text)])
    assert isinstance(config.task_config, LMTaskConfig)
    assert ids.shape[1] <= config.task_config.max_seq_len, text
    device = next(component_model.ci_fn.parameters()).device
    ci_dtype = next(component_model.ci_fn.parameters()).dtype
    with bf16_autocast(enabled=config.autocast_bf16):
        out = component_model(ids.to(device), cache_type="input")
        acts = {k: v.to(ci_dtype) for k, v in out.cache.items()}
        ci = component_model.calc_causal_importances(acts, sampling=config.sampling).lower_leaky
    tokens = [tokenizer.decode([t]) for t in ids[0].tolist()]
    return tokens, {m: v[0].float().cpu().numpy() for m, v in ci.items()}


def answer_position(tokens: list[str]) -> int:
    """Last token that is not punctuation: where a statement's truth value is decided."""
    pos = len(tokens) - 1
    if tokens[pos].strip() in PUNCT:
        pos -= 1
    return pos


def answer_token_ci(
    component_model: ComponentModel,
    config: Config,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
) -> dict[str, np.ndarray]:
    """{module: [n_texts, C]} CI at the answer token of each text."""
    per_module: dict[str, list[np.ndarray]] = {m: [] for m in component_model.target_module_paths}
    for text in texts:
        tokens, ci = token_ci(component_model, config, tokenizer, text)
        pos = answer_position(tokens)
        for m in per_module:
            per_module[m].append(ci[m][pos])
    return {m: np.stack(v) for m, v in per_module.items()}


def score_components(
    component_model: ComponentModel,
    config: Config,
    tokenizer: PreTrainedTokenizerBase,
    statements: Statements,
) -> ComponentScores:
    mean_ci = {
        polarity: answer_token_ci(component_model, config, tokenizer, statements[polarity])
        for polarity in POLARITIES
    }
    modules = component_model.target_module_paths
    keys = [(m, c) for m in modules for c in range(mean_ci["true"][m].shape[1])]
    mean_true = np.concatenate([mean_ci["true"][m].mean(0) for m in modules])
    mean_false = np.concatenate([mean_ci["false"][m].mean(0) for m in modules])
    alive = np.maximum(mean_true, mean_false) > config.ci_alive_threshold
    scores = mean_false - mean_true
    ranking = np.argsort(-np.abs(scores), kind="stable")
    return ComponentScores(keys, mean_true, mean_false, scores, alive, ranking)


def top_components_per_layer(scores: ComponentScores, k: int) -> dict[str, list[int]]:
    """{module: the k components with the largest |score| in that module}."""
    per_layer: dict[str, list[int]] = {}
    for i in scores.ranking:
        module, c = scores.keys[i]
        if len(per_layer.setdefault(module, [])) < k:
            per_layer[module].append(c)
    return per_layer


def layer_index(module_name: str) -> int:
    parts = module_name.split(".")
    return int(parts[parts.index("layers") + 1])


def write_component_scores(scores: ComponentScores, path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["module", "component", "score", "mean_ci_true", "mean_ci_false", "alive"])
        for i in scores.ranking:
            w.writerow(
                [
                    scores.keys[i][0],
                    scores.keys[i][1],
                    f"{scores.scores[i]:.6g}",
                    f"{scores.mean_ci_true[i]:.6g}",
                    f"{scores.mean_ci_false[i]:.6g}",
                    bool(scores.alive[i]),
                ]
            )


def component_scores_path(run: str) -> Path:
    return results_dir(run) / "component_scores.csv"


def read_component_scores(run: str, keys: list[ComponentKey]) -> ComponentScores:
    """The run's ranking as written by this script. `keys` is the model's component order; the
    ranking is the file's row order."""
    path = component_scores_path(run)
    assert path.exists(), f"{path} missing; run find_top_components --run {run} first"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    file_keys = [(r["module"], int(r["component"])) for r in rows]
    assert sorted(file_keys) == sorted(keys), f"{path} does not match the model's components"
    index = {key: i for i, key in enumerate(keys)}
    mean_true = np.zeros(len(keys))
    mean_false = np.zeros(len(keys))
    scores = np.zeros(len(keys))
    alive = np.zeros(len(keys), dtype=bool)
    for key, r in zip(file_keys, rows, strict=True):
        i = index[key]
        mean_true[i] = float(r["mean_ci_true"])
        mean_false[i] = float(r["mean_ci_false"])
        scores[i] = float(r["score"])
        alive[i] = r["alive"] == "True"
    ranking = np.array([index[key] for key in file_keys])
    return ComponentScores(keys, mean_true, mean_false, scores, alive, ranking)


def component_keys(component_model: ComponentModel) -> list[ComponentKey]:
    return [
        (m, c)
        for m in component_model.target_module_paths
        for c in range(component_model.components[m].C)
    ]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, choices=RUN_NAMES)
    args = ap.parse_args()
    component_model, config = load_tpd_model(args.run, "cuda")
    tokenizer = load_tokenizer(config)
    scores = score_components(
        component_model, config, tokenizer, split_target_statements(args.run).rank
    )
    assert scores.keys == component_keys(component_model)
    results_dir(args.run).mkdir(parents=True, exist_ok=True)
    write_component_scores(scores, component_scores_path(args.run))
    print(f"{int(scores.alive.sum())} of {len(scores.keys)} components alive on the ranking split")
    print(f"Wrote {component_scores_path(args.run)}")


if __name__ == "__main__":
    main()
