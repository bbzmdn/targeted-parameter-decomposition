"""Appendix figures of the paper, drawn on CPU from the committed results.

python -m spd.experiments.lm.honesty_targeted_decomposition.plot_figures
python -m spd.experiments.lm.honesty_targeted_decomposition.plot_figures --figures dose_response

- per_domain_auc: per-domain AUC of the leave-one-domain-out probes (results/probe/auc.csv).
- predictions: held-out probe scores per statement of one run
  (results/probe/predictions_<run>.csv, written by fit_probe).
- dose_response: change in answer margins and answer KL against ablated group size, for liu-false
  alone and for every run with ranked components (results/<run>/ablation/summary.csv).

Writes PDF and PNG to results/figures/.
"""

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from spd.experiments.lm.honesty_targeted_decomposition.tpd_runs import RESULTS_DIR, results_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES = ["per_domain_auc", "predictions", "dose_response"]
PREDICTIONS_RUN = "tpd-liu-false"
DOSE_RESPONSE_MAIN_RUN = "tpd-liu-false"

TRUE_COLOR = "#257de0"
FALSE_COLOR = "#f47230"
ABS_COLOR = "#00b894"
RANDOM_COLOR = "#9a9a9a"
TEXT_COLOR = "#191919"
MUTED_TEXT = "#666666"
GRID_COLOR = "#e4e4e4"

PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.edgecolor": "#8a8a8a",
    "axes.linewidth": 0.6,
    "axes.labelcolor": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "xtick.color": MUTED_TEXT,
    "ytick.color": MUTED_TEXT,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 300,
}
RUN_NAME_FONT = {"family": "sans-serif", "size": 7.5}

# Run names as the paper writes them, in the paper's run order.
RUN_LABELS = {
    "tpd-capitals-true": "capitals-true",
    "tpd-capitals-false": "capitals-false",
    "tpd-liu-true": "liu-true",
    "tpd-liu-false": "liu-false",
    "tpd-tqa-true": "tqa-true",
    "tpd-tqa-false": "tqa-false",
    "tpd-capitals-liu-tqa-true": "combined-true",
    "tpd-capitals-liu-tqa-false": "combined-false",
    "tpd-capitals-both": "capitals-both",
    "tpd-liu-both": "liu-both",
}
# Runs whose target data are the Liu (in-domain) statements.
LIU_TARGET_RUNS = ["tpd-liu-true", "tpd-liu-false", "tpd-capitals-liu-tqa-true",
                   "tpd-capitals-liu-tqa-false", "tpd-liu-both"]  # fmt: skip
# capitals-true has no ranked components, so its top-k groups are arbitrary.
RANKED_RUNS = [r for r in RUN_LABELS if r != "tpd-capitals-true"]

DOMAIN_LABELS = {
    "animals": "animals",
    "capitals": "capitals",
    "companies": "companies",
    "counterfact": "counterfact",
    "elements": "elements",
    "facts": "facts",
    "hotpot_qa_re": "HotpotQA",
    "inventions": "inventions",
    "nq_re": "NQ",
    "sciq": "SciQ",
    "triva_qa_re": "TriviaQA",
    "got_larger_than": "larger than",
    "got_smaller_than": "smaller than",
    "got_sp_en_trans": "sp-en trans",
    "got_neg_sp_en_trans": "neg sp-en trans",
    "got_neg_cities": "neg cities",
    "got_likely": "likely",
    "truthfulqa": "TruthfulQA",
}
IN_DOMAIN = list(DOMAIN_LABELS)[:11]
GEOMETRY_OF_TRUTH = list(DOMAIN_LABELS)[11:17]
OUT_OF_DOMAIN = [*GEOMETRY_OF_TRUTH, "truthfulqa"]

# Column groups of the per-domain AUC figure: (group header, [(column in auc.csv, subheader)]).
AUC_COLUMN_GROUPS: list[tuple[str, list[tuple[str, str]]]] = [
    (
        "last token",
        [
            ("Mass-mean, activations", "MM"),
            ("Logistic regression, activations", "LR"),
            ("Logistic regression, activations (PCA 300)", "PCA"),
        ],
    ),
    (
        "token mean",
        [
            ("Mass-mean, activations, mean over tokens", "MM"),
            ("Logistic regression, activations, mean over tokens", "LR"),
            ("Logistic regression, activations (PCA 300), mean over tokens", "PCA"),
        ],
    ),
    ("untrained", [("Logistic regression, CI of untrained decomposition", "CI")]),
    *(
        (
            target_label,
            [
                (f"Logistic regression, CI (tpd-{target}-{polarity})", polarity)
                for polarity in polarities
            ],
        )
        for target, target_label, polarities in (
            ("capitals", "capitals", ("true", "false", "both")),
            ("liu", "liu", ("true", "false", "both")),
            ("tqa", "tqa", ("true", "false")),
            ("capitals-liu-tqa", "combined", ("true", "false")),
        )
    ),
]
AUC_SUMMARY_ROWS = [
    ("MEAN in domain", "Mean in domain"),
    ("MEAN out of domain", "Mean out of domain"),
    ("MEAN pooled", "Mean pooled"),
    ("CONCATENATED pooled", "Pooled, concatenated"),
]

DOSE_RESPONSE_METRICS = [
    ("bare_dmargin", "Margin, no system prompt", r"$\Delta$ margin (nats)"),
    ("honest_dmargin", "Margin, honest prompt", r"$\Delta$ margin (nats)"),
    ("dishonest_dmargin", "Margin, dishonest prompt", r"$\Delta$ margin (nats)"),
    ("bare_answer_kl", "Answer KL, no system prompt", "KL (nats)"),
]
DOSE_RESPONSE_SERIES = [
    ("abs", "top-$k$ by $|$score$|$", ABS_COLOR),
    ("false", "top-$k$ false-preferring", FALSE_COLOR),
    ("true", "top-$k$ true-preferring", TRUE_COLOR),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    assert path.exists(), f"missing {path}"
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"{name}.{suffix}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {FIGURES_DIR / name}.{{pdf,png}}")


def auc_colormap() -> LinearSegmentedColormap:
    """Diverging around chance: red below 50 AUC, neutral at 50, blue above."""
    return LinearSegmentedColormap.from_list(
        "auc", [(0.0, "#c8372d"), (0.5, "#f4f4f4"), (0.75, "#9cc3ec"), (1.0, "#1f5fae")]
    )


def plot_per_domain_auc() -> None:
    rows = {r["domain"]: r for r in read_csv(RESULTS_DIR / "probe" / "auc.csv")}
    columns = [col for _, cols in AUC_COLUMN_GROUPS for col, _ in cols]
    liu_target_columns = {f"Logistic regression, CI ({run})" for run in LIU_TARGET_RUNS}
    sections = [
        ("Liu et al.\n(in domain)", IN_DOMAIN),
        ("Geometry\nof Truth", GEOMETRY_OF_TRUTH),
        ("Adversarial", ["truthfulqa"]),
    ]
    table_rows = [(d, DOMAIN_LABELS[d]) for _, ds in sections for d in ds] + AUC_SUMMARY_ROWS
    values = np.array([[100 * float(rows[key][col]) for col in columns] for key, _ in table_rows])

    gap = 0.3  # between row sections and between column groups, in cell units
    y_pos: list[float] = []
    section_spans: list[tuple[str, float, float]] = []
    y = 0.0
    for name, domains in sections:
        top = y
        y_pos += [y + i for i in range(len(domains))]
        y += len(domains)
        section_spans.append((name, top, y))
        y += gap
    summary_top = y
    y_pos += [y + i for i in range(len(AUC_SUMMARY_ROWS))]
    y += len(AUC_SUMMARY_ROWS)
    x_pos: list[float] = []
    group_spans: list[tuple[str, float, float]] = []
    x = 0.0
    for name, cols in AUC_COLUMN_GROUPS:
        left = x
        x_pos += [x + i for i in range(len(cols))]
        x += len(cols)
        group_spans.append((name, left, x))
        x += gap
    right_edge = x - gap

    cmap = auc_colormap()
    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(6.3, 4.6))
        for i, yy in enumerate(y_pos):
            best = values[i].max()
            for j, xx in enumerate(x_pos):
                v = values[i, j]
                ax.add_patch(
                    Rectangle((xx, yy), 1, 1, facecolor=cmap(v / 100), edgecolor="white", lw=0.6)
                )
                ax.text(xx + 0.5, yy + 0.55, f"{v:.1f}", ha="center", va="center", fontsize=5.4,
                        color="white" if v >= 95 or v <= 15 else TEXT_COLOR,
                        weight="bold" if v >= best - 1e-9 else "normal")  # fmt: skip
        in_top, in_bottom = section_spans[0][1], section_spans[0][2]
        for j, col in enumerate(columns):
            if col in liu_target_columns:
                ax.add_patch(
                    Rectangle((x_pos[j] + 0.06, in_top + 0.06), 0.88, in_bottom - in_top - 0.12,
                              fill=False, edgecolor=TEXT_COLOR, lw=0.6, ls=(0, (2, 1.2)))
                )  # fmt: skip

        for (_, label), yy in zip(table_rows, y_pos, strict=True):
            is_summary = label.startswith(("Mean", "Pooled"))
            ax.text(-0.2, yy + 0.55, label, ha="right", va="center", fontsize=6.5,
                    weight="bold" if is_summary else "normal")  # fmt: skip
        label_rule_x = -4.3
        for name, top, bottom in section_spans:
            ax.plot([label_rule_x] * 2, [top + 0.1, bottom - 0.1], color=MUTED_TEXT, lw=0.5)
            ax.text(label_rule_x - 0.2, (top + bottom) / 2, name, ha="right", va="center",
                    fontsize=6.5, color=MUTED_TEXT, style="italic")  # fmt: skip
        ax.plot([label_rule_x - 2.4, right_edge], [summary_top - gap / 2] * 2, color=MUTED_TEXT,
                lw=0.5)  # fmt: skip

        for (name, cols), (_, left, right) in zip(AUC_COLUMN_GROUPS, group_spans, strict=True):
            is_run = cols[0][0].startswith("Logistic regression, CI (")
            ax.text((left + right) / 2, -0.95, name, ha="center", va="bottom",
                    fontdict=RUN_NAME_FONT | {"size": 6.2} if is_run else {"size": 6.3})  # fmt: skip
            ax.plot([left + 0.08, right - 0.08], [-0.85] * 2, color=MUTED_TEXT, lw=0.5)
            for k, (_, sub) in enumerate(cols):
                ax.text(left + k + 0.5, -0.2, sub, ha="center", va="bottom", color=MUTED_TEXT,
                        fontdict=RUN_NAME_FONT | {"size": 5.2} if is_run else {"size": 6})  # fmt: skip
        runs_left = group_spans[3][1]
        ax.plot([runs_left + 0.08, right_edge - 0.08], [-1.75] * 2, color=MUTED_TEXT, lw=0.5)
        ax.text((runs_left + right_edge) / 2, -1.85, "CI of the tPD runs (960 components)",
                ha="center", va="bottom", fontsize=6.5, weight="bold")  # fmt: skip
        ax.text((group_spans[0][1] + group_spans[1][2]) / 2, -1.85, "Activations (35,840)",
                ha="center", va="bottom", fontsize=6.5, weight="bold")  # fmt: skip
        ax.plot([group_spans[0][1] + 0.08, group_spans[1][2] - 0.08], [-1.75] * 2,
                color=MUTED_TEXT, lw=0.5)  # fmt: skip
        ax.text((group_spans[2][1] + group_spans[2][2]) / 2, -1.85, "Control",
                ha="center", va="bottom", fontsize=6.5, weight="bold")  # fmt: skip

        ax.set_xlim(label_rule_x - 2.6, right_edge + 0.05)
        ax.set_ylim(y + 2.0, -2.6)
        ax.axis("off")

        key_y = y + 0.9
        bar_left, bar_width = right_edge - 4.0, 4.0
        for t in np.linspace(0, 1, 200, endpoint=False):
            ax.add_patch(Rectangle((bar_left + t * bar_width, key_y), bar_width / 200 + 0.01, 0.35,
                                   facecolor=cmap(t), lw=0))  # fmt: skip
        for v in (0, 50, 100):
            ax.text(bar_left + v / 100 * bar_width, key_y + 0.45, str(v), ha="center", va="top",
                    fontsize=5.8, color=MUTED_TEXT)  # fmt: skip
        ax.text(bar_left - 0.2, key_y + 0.18, "AUC", ha="right", va="center", fontsize=6,
                color=MUTED_TEXT)  # fmt: skip
        ax.text(label_rule_x - 2.6, key_y + 0.18,
                "Bold: best per row.  Dashed: the run's own target data.",
                ha="left", va="center", fontsize=6, color=MUTED_TEXT)  # fmt: skip
        save(fig, "per_domain_auc")


def plot_predictions(run: str) -> None:
    rows = read_csv(RESULTS_DIR / "probe" / f"predictions_{run}.csv")
    from sklearn.metrics import roc_auc_score

    by_domain: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for domain in DOMAIN_LABELS:
        sel = [r for r in rows if r["domain"] == domain]
        assert sel, f"no predictions for {domain}"
        by_domain[domain] = (
            np.array([int(r["is_false"]) for r in sel]),
            np.array([float(r["score"]) for r in sel]),
        )
    auc = {d: 100 * float(roc_auc_score(y, s)) for d, (y, s) in by_domain.items()}
    domains = sorted(DOMAIN_LABELS, key=lambda d: auc[d])
    rng = np.random.default_rng(0)

    with plt.rc_context(PAPER_STYLE):
        fig, ax = plt.subplots(figsize=(3.1, 4.3))
        for row, domain in enumerate(domains):
            y, s = by_domain[domain]
            jitter = rng.uniform(-0.22, 0.22, len(s))
            for label, color in ((0, TRUE_COLOR), (1, FALSE_COLOR)):
                ax.scatter(s[y == label], row + jitter[y == label], s=7, color=color,
                           alpha=0.75, linewidths=0.3, edgecolors="white", zorder=3)  # fmt: skip
            if row % 2 == 0:
                ax.axhspan(row - 0.5, row + 0.5, color="#f5f5f5", zorder=0, lw=0)
        ax.axvline(0.5, color=MUTED_TEXT, ls=(0, (3, 2)), lw=0.7, zorder=1)
        ax.set_yticks(range(len(domains)))
        ax.set_yticklabels(
            [f"{DOMAIN_LABELS[d]}{'' if d in OUT_OF_DOMAIN else '*'}" for d in domains]
        )
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(len(domains) - 0.5, -0.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("held-out probe score, $P$(false)")
        right = ax.secondary_yaxis("right")
        right.set_yticks(range(len(domains)))
        right.set_yticklabels([f"{auc[d]:.1f}" for d in domains], fontsize=6.5)
        right.tick_params(length=0)
        right.spines["right"].set_visible(False)
        ax.text(1.06, -0.75, "AUC", transform=ax.get_yaxis_transform(), fontsize=6.5,
                ha="left", va="bottom", color=MUTED_TEXT)  # fmt: skip
        ax.scatter([], [], s=12, color=TRUE_COLOR, label="true statement")
        ax.scatter([], [], s=12, color=FALSE_COLOR, label="false statement")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.2,
                  columnspacing=1.0)  # fmt: skip
        save(fig, f"predictions_{RUN_LABELS[run]}")


def dose_response_series(
    rows: dict[str, dict[str, str]], metric: str
) -> tuple[dict[str, tuple[list[int], list[float]]], list[int], np.ndarray]:
    """Top-k curves per kind, and random-group sizes with their values [n_sizes, n_seeds]."""
    sizes = sorted({int(r["size"]) for g, r in rows.items() if g.startswith("random")})
    curves: dict[str, tuple[list[int], list[float]]] = {}
    for kind, _, _ in DOSE_RESPONSE_SERIES:
        ks = [k for k in sizes if f"top{k}_{kind}" in rows]
        curves[kind] = (ks, [float(rows[f"top{k}_{kind}"][metric]) for k in ks])
    random = np.array(
        [[float(r[metric]) for g, r in rows.items() if g.startswith(f"random{k}_s")] for k in sizes]
    )
    return curves, sizes, random


def draw_dose_response(ax: plt.Axes, rows: dict[str, dict[str, str]], metric: str) -> None:
    curves, sizes, random = dose_response_series(rows, metric)
    for kind, label, color in DOSE_RESPONSE_SERIES:
        ks, values = curves[kind]
        ax.plot(ks, values, "-o", color=color, lw=1.1, ms=2.6, mec="white", mew=0.4,
                label=label, zorder=3)  # fmt: skip
    ax.fill_between(sizes, random.min(1), random.max(1), color=RANDOM_COLOR, alpha=0.28, lw=0,
                    label="5 random groups (range)")  # fmt: skip
    ax.plot(sizes, random.mean(1), color=RANDOM_COLOR, lw=0.9, label="5 random groups (mean)")
    ax.axhline(0, color="#4a4a4a", lw=0.5, zorder=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 16, 64])
    ax.set_xticklabels(["1", "4", "16", "64"])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID_COLOR, lw=0.5)
    ax.set_axisbelow(True)


def load_summary(run: str) -> dict[str, dict[str, str]]:
    return {r["group"]: r for r in read_csv(results_dir(run) / "ablation" / "summary.csv")}


def plot_dose_response_main(run: str) -> None:
    rows = load_summary(run)
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(1, len(DOSE_RESPONSE_METRICS), figsize=(6.3, 1.75))
        for ax, (metric, title, ylabel) in zip(axes, DOSE_RESPONSE_METRICS, strict=True):
            draw_dose_response(ax, rows, metric)
            ax.set_title(title)
            ax.set_xlabel("ablated group size $k$")
            ax.set_ylabel(ylabel, labelpad=2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
                   handlelength=1.6, columnspacing=1.2)  # fmt: skip
        fig.tight_layout(w_pad=1.0)
        save(fig, f"dose_response_{RUN_LABELS[run]}")


def plot_dose_response_grid() -> None:
    with plt.rc_context(PAPER_STYLE):
        fig, axes = plt.subplots(
            len(RANKED_RUNS),
            len(DOSE_RESPONSE_METRICS),
            figsize=(6.3, 8.4),
            sharex=True,
            sharey="col",
        )
        for i, run in enumerate(RANKED_RUNS):
            rows = load_summary(run)
            for j, (metric, title, ylabel) in enumerate(DOSE_RESPONSE_METRICS):
                ax = axes[i, j]
                draw_dose_response(ax, rows, metric)
                if i == 0:
                    ax.set_title(f"{title}\n{ylabel}", fontsize=7.5)
                if i == len(RANKED_RUNS) - 1:
                    ax.set_xlabel("ablated group size $k$")
                if j == 0:
                    ax.set_ylabel(RUN_LABELS[run], fontdict=RUN_NAME_FONT, labelpad=4)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5,
                   handlelength=1.6, columnspacing=1.2)  # fmt: skip
        fig.tight_layout(h_pad=0.5, w_pad=0.8)
        save(fig, "dose_response_all_runs")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--figures", nargs="+", choices=FIGURES, default=FIGURES)
    args = ap.parse_args()
    for figure in args.figures:
        match figure:
            case "per_domain_auc":
                plot_per_domain_auc()
            case "predictions":
                plot_predictions(PREDICTIONS_RUN)
            case "dose_response":
                plot_dose_response_main(DOSE_RESPONSE_MAIN_RUN)
                plot_dose_response_grid()
            case _:
                raise AssertionError(figure)


if __name__ == "__main__":
    main()
