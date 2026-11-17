"""Is the truth verdict still readable from the residual stream after ablating every component?

python -m spd.experiments.lm.honesty_targeted_decomposition.recomputation_probe --run tpd-liu-false

For every statement of the 18 evaluation domains (as in fit_probe.py), the residual stream at the
last token is recorded at the input of every layer from the first decomposed layer to the end
(the last entry is after the final norm), once for the original model and once with all 960
components ablated (masks 0, delta on, see group_ablation.ablate). Per layer, a mass-mean probe is
evaluated leave-one-domain-out in three ways:

- unablated: fit and test on original activations.
- transfer: fit on original activations of the training domains, test on ablated activations of
  the held-out domain. The original truth direction still separating true from false after
  ablation, at layers past the decomposed ones, is the signature of downstream recomputation.
- refit: fit and test on ablated activations (the information is there, possibly rotated).
- transfer, untrained s<seed>: as transfer, but ablating all components of an untrained
  decomposition, for three init seeds (seed 0 is fit_probe.py's untrained control). Any
  perturbation of the down-projections lowers the transfer AUC somewhat; only a drop beyond this
  control is specific to the trained components.

Each ablation's size is measured as KL(original || ablated) per token on Pile text, since the
trained components sum to roughly W and untrained ones do not.

Writes summary.csv (mean AUC per layer, probe and domain group), auc.csv (per domain),
pile_kl.csv and recomputation.png to results/<run>/recomputation/.
"""

import argparse
import csv
import gc
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from spd.experiments.lm.honesty_targeted_decomposition.find_top_components import (
    ComponentKey,
    layer_index,
)
from spd.experiments.lm.honesty_targeted_decomposition.fit_probe import (
    Dataset,
    domain_groups,
    load_dataset,
    mass_mean,
)
from spd.experiments.lm.honesty_targeted_decomposition.group_ablation import (
    ablate,
    kl,
    load_nontarget,
    nontarget_logprobs,
)
from spd.experiments.lm.honesty_targeted_decomposition.tpd_runs import (
    RUN_NAMES,
    build_component_model,
    load_tokenizer,
    load_tpd_config,
    load_trained_weights,
    results_dir,
)
from spd.models.component_model import ComponentModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

UNTRAINED_SEEDS = [0, 1, 2]
N_NONTARGET = 16
NONTARGET_BATCH_SIZE = 8


def untrained_probe(seed: int) -> str:
    return f"transfer, untrained s{seed}"


PROBES = ["unablated", "transfer", "refit", *(untrained_probe(s) for s in UNTRAINED_SEEDS)]


@torch.no_grad()
def last_token_residuals(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    first_layer: int,
) -> np.ndarray:
    """[n_positions, n_texts, d_model]: residual stream at the last token, at the input of every
    layer from first_layer on, plus the final (normed) output."""
    rows = []
    for text in texts:
        ids = torch.tensor([tokenizer.encode(text)]).to("cuda")
        hidden = model(ids, output_hidden_states=True).hidden_states
        rows.append(torch.stack([h[0, -1].float() for h in hidden[first_layer:]]).cpu().numpy())
    return np.stack(rows, axis=1)


def transfer_auc(x_fit: np.ndarray, x_test: np.ndarray, data: Dataset) -> dict[str, float]:
    """Leave-one-domain-out mass-mean: fit on x_fit of the training domains, score x_test of the
    held-out domain."""
    auc = {}
    for held in data.domain_names:
        tr, te = data.domains != held, data.domains == held
        scores, _ = mass_mean(x_fit[tr], data.y[tr], data.domains[tr], x_test[te])
        auc[held] = float(roc_auc_score(data.y[te], scores))
    return auc


def plot(
    summary: list[dict[str, object]],
    pile_kl: dict[str, float],
    first_decomposed: int,
    last_decomposed: int,
    title: str,
    path: Path,
) -> None:
    groups = ["in domain", "out of domain"]
    fig, axes = plt.subplots(1, len(groups), figsize=(11, 3.8), sharey=True)
    styles = {
        "unablated": ("black", "-", "o", "unablated"),
        "transfer": ("tab:red", "-", "o", f"transfer (Pile KL {pile_kl['trained']:.3f})"),
        "refit": ("tab:blue", "-", "o", "refit"),
    }
    for s in UNTRAINED_SEEDS:
        kl_s = pile_kl[f"untrained s{s}"]
        styles[untrained_probe(s)] = ("tab:grey", "--", ".", f"untrained s{s} (KL {kl_s:.3f})")
    for ax, group in zip(axes, groups, strict=True):
        for probe in PROBES:
            rows = [r for r in summary if r["probe"] == probe and r["group"] == group]
            color, ls, marker, label = styles[probe]
            ax.plot(
                [r["layer"] for r in rows],
                [r["auc"] for r in rows],
                marker=marker,
                color=color,
                ls=ls,
                label=label,
            )
        ax.axvspan(first_decomposed, last_decomposed + 1, color="grey", alpha=0.15)
        ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_title(f"{group} (mean over domains)")
        ax.set_xlabel("residual stream before layer (last = after final norm)")
        ax.set_xticks(sorted({int(str(r["layer"])) for r in summary}))
    axes[0].set_ylabel("mass-mean AUC")
    axes[0].legend(fontsize=7)
    fig.suptitle(
        f"{title}: all components ablated (grey: between the decomposed layers' inputs and outputs)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", required=True, choices=RUN_NAMES)
    args = ap.parse_args()

    out_dir = results_dir(args.run) / "recomputation"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    groups = domain_groups(data)

    config = load_tpd_config(args.run)
    tokenizer = load_tokenizer(config)
    nontarget_ids = load_nontarget(config, tokenizer, N_NONTARGET)

    def all_components(model: ComponentModel) -> list[ComponentKey]:
        return [(m, c) for m in model.target_module_paths for c in range(model.components[m].C)]

    def measure(model: ComponentModel) -> tuple[np.ndarray, list[torch.Tensor]]:
        first = min(layer_index(m) for m in model.target_module_paths)
        x = last_token_residuals(model.target_model, tokenizer, data.texts, first)
        nt = nontarget_logprobs(model.target_model, nontarget_ids, NONTARGET_BATCH_SIZE, "cuda")
        return x, nt

    def mean_kl(original: list[torch.Tensor], ablated: list[torch.Tensor]) -> float:
        per_token = [kl(a, b).flatten() for a, b in zip(original, ablated, strict=True)]
        return torch.cat(per_token).mean().item()

    def untrained_model(seed: int) -> ComponentModel:
        torch.manual_seed(seed)
        return build_component_model(config, "cuda")

    model = untrained_model(UNTRAINED_SEEDS[0])
    x_orig, nt_orig = measure(model)
    x_untrained: dict[int, np.ndarray] = {}
    pile_kl: dict[str, float] = {}
    for seed in UNTRAINED_SEEDS:
        if seed != UNTRAINED_SEEDS[0]:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model = untrained_model(seed)
        with ablate(model, all_components(model), mask_value=0.0):
            x_untrained[seed], nt = measure(model)
        pile_kl[f"untrained s{seed}"] = mean_kl(nt_orig, nt)
    load_trained_weights(model, args.run)
    with ablate(model, all_components(model), mask_value=0.0):
        x_abl, nt = measure(model)
    pile_kl["trained"] = mean_kl(nt_orig, nt)
    print("Pile KL of the ablation:", {k: round(v, 4) for k, v in pile_kl.items()}, flush=True)
    decomposed = sorted(layer_index(m) for m in model.target_module_paths)

    hidden_idx = list(range(decomposed[0], decomposed[0] + x_orig.shape[0]))
    per_domain: list[dict[str, object]] = []
    summary: list[dict[str, object]] = []
    for li, layer in enumerate(hidden_idx):
        aucs = {
            "unablated": transfer_auc(x_orig[li], x_orig[li], data),
            "transfer": transfer_auc(x_orig[li], x_abl[li], data),
            "refit": transfer_auc(x_abl[li], x_abl[li], data),
            **{
                untrained_probe(seed): transfer_auc(x_orig[li], x_untrained[seed][li], data)
                for seed in UNTRAINED_SEEDS
            },
        }
        for probe, auc in aucs.items():
            per_domain.extend(
                {"layer": layer, "probe": probe, "domain": d, "auc": auc[d]} for d in auc
            )
            for group, domains in groups.items():
                summary.append(
                    {
                        "layer": layer,
                        "probe": probe,
                        "group": group,
                        "auc": float(np.mean([auc[d] for d in domains])),
                    }
                )
        print(
            f"before layer {layer:2d}: "
            + "  ".join(
                f"{p} "
                + "/".join(
                    f"{100 * np.mean([aucs[p][d] for d in ds]):.1f}" for ds in groups.values()
                )
                for p in PROBES
            )
            + "  (in/out/pooled)",
            flush=True,
        )

    with open(out_dir / "pile_kl.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ablation", "pile_kl"])
        w.writerows([name, f"{value:.6f}"] for name, value in pile_kl.items())
    for name, rows in (("summary.csv", summary), ("auc.csv", per_domain)):
        with open(out_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})
    plot(summary, pile_kl, decomposed[0], decomposed[-1], args.run, out_dir / "recomputation.png")


if __name__ == "__main__":
    main()
