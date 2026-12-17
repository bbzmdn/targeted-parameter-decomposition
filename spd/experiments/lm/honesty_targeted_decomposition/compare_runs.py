"""Cross-run comparisons of the honesty tPD runs: token positions, score overlap, layer spread and
component alignment.

python -m spd.experiments.lm.honesty_targeted_decomposition.compare_runs
python -m spd.experiments.lm.honesty_targeted_decomposition.compare_runs --alignment

From the committed results (CPU only):
- positions.csv: per run, how many of the components shown in the token firing pages (top 8 per
  layer) have mean CI on false statements that differs from that on true statements by more
  than THRESHOLD, at the answer token and at the full stop. Read from token_firing/L<layer>.html,
  which holds the CI of every token of the shown held-out statements.
- shared_components.csv: answer-token and full-stop CI of every component that is in the top 10
  (by |score|) of more than one run, in each run whose token firing pages show it. capitals-true
  is left out, since all its scores are zero.
- score_correlation.csv: Pearson correlation of the 960 component scores between every pair of runs.
- layer_spread.csv: number of layers holding each run's top 8 false-preferring components.

With --alignment (downloads the checkpoints, no GPU needed):
- alignment.csv: per pair of runs, mean |cos| between the output directions U_c of components with
  the same (layer, index), mean of the largest |cos| with any other index of the same layer, and how
  many components have their closest match at the same index.

Writes to results/compare_runs/.
"""

import argparse
import csv
import html
import itertools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from spd.experiments.lm.honesty_targeted_decomposition.tpd_runs import (
    RESULTS_DIR,
    RUN_NAMES,
    checkpoint_path,
    results_dir,
)

THRESHOLD = 0.1
TOP_K_SHARED = 10
TOP_K_SPREAD = 8
FULL_STOP = "."

H2_RE = re.compile(r"<h2>component (\d+) ")
EXAMPLE_RE = re.compile(r'<div class="example"><span class="(true|false)">')
TOKEN_RE = re.compile(r'<span style="([^"]*)" title="([0-9.]+)">(.*?)</span>')


@dataclass
class ShownStatement:
    polarity: str
    tokens: list[str]
    ci: list[float]
    answer_pos: int


def parse_token_firing(path: Path) -> dict[int, list[ShownStatement]]:
    """Component index -> CI of every token of every statement shown for it."""
    shown: dict[int, list[ShownStatement]] = {}
    component = None
    for line in path.read_text().splitlines():
        if m := H2_RE.match(line):
            component = int(m.group(1))
            shown[component] = []
        elif m := EXAMPLE_RE.match(line):
            assert component is not None
            spans = TOKEN_RE.findall(line)
            answer = [i for i, (style, _, _) in enumerate(spans) if "border-bottom" in style]
            assert len(answer) == 1, line
            shown[component].append(
                ShownStatement(
                    polarity=m.group(1),
                    tokens=[html.unescape(tok) for _, _, tok in spans],
                    ci=[float(v) for _, v, _ in spans],
                    answer_pos=answer[0],
                )
            )
    assert shown, f"no components in {path}"
    return shown


def full_stop_pos(s: ShownStatement) -> int | None:
    """The full stop ending the statement, if the statement ends with one."""
    last = len(s.tokens) - 1
    return last if s.tokens[last].strip() == FULL_STOP and last > s.answer_pos else None


def mean_ci_at(statements: list[ShownStatement], polarity: str, position: str) -> float:
    values = []
    for s in statements:
        if s.polarity != polarity:
            continue
        pos = s.answer_pos if position == "answer" else full_stop_pos(s)
        if pos is not None:
            values.append(s.ci[pos])
    assert values, (polarity, position)
    return float(np.mean(values))


def token_firing_pages(run: str) -> dict[int, dict[int, list[ShownStatement]]]:
    """Layer -> component -> shown statements."""
    pages = sorted((results_dir(run) / "token_firing").glob("L*.html"))
    assert pages, f"no token firing pages for {run}"
    return {int(p.stem[1:]): parse_token_firing(p) for p in pages}


def read_scores(run: str) -> dict[tuple[int, int], float]:
    """(layer, component) -> score (mean CI false - mean CI true at the answer token)."""
    with open(results_dir(run) / "component_scores.csv") as f:
        return {
            (int(r["module"].split(".")[2]), int(r["component"])): float(r["score"])
            for r in csv.DictReader(f)
        }


def position_rows(runs: list[str]) -> list[dict[str, object]]:
    rows = []
    for run in runs:
        counts = {
            f"{pos}_prefers_{pol}": 0
            for pos in ("answer", "full_stop")
            for pol in ("false", "true")
        }
        n_shown = 0
        for components in token_firing_pages(run).values():
            for statements in components.values():
                n_shown += 1
                for pos in ("answer", "full_stop"):
                    diff = mean_ci_at(statements, "false", pos) - mean_ci_at(
                        statements, "true", pos
                    )
                    if diff > THRESHOLD:
                        counts[f"{pos}_prefers_false"] += 1
                    elif diff < -THRESHOLD:
                        counts[f"{pos}_prefers_true"] += 1
        rows.append({"run": run, "n_shown": n_shown, **counts})
    return rows


def shared_component_rows(runs: list[str]) -> list[dict[str, object]]:
    scores = {run: read_scores(run) for run in runs}
    ranks = {
        run: {key: r + 1 for r, key in enumerate(sorted(s, key=lambda k: -abs(s[k])))}
        for run, s in scores.items()
    }
    ranked_runs = [run for run in runs if any(scores[run].values())]  # capitals-true: all zero
    top = {run: {k for k, r in ranks[run].items() if r <= TOP_K_SHARED} for run in ranked_runs}
    counts: dict[tuple[int, int], int] = {}
    for keys in top.values():
        for k in keys:
            counts[k] = counts.get(k, 0) + 1
    shared = sorted(k for k, n in counts.items() if n > 1)
    pages = {run: token_firing_pages(run) for run in runs}
    rows = []
    for layer, c in shared:
        for run in ranked_runs:
            statements = pages[run][layer].get(c)
            if statements is None:
                continue
            rows.append(
                {
                    "layer": layer,
                    "component": c,
                    "run": run,
                    "rank": ranks[run][(layer, c)],
                    "in_top": (layer, c) in top[run],
                    **{
                        f"{pos}_{pol}": round(mean_ci_at(statements, pol, pos), 3)
                        for pos in ("answer", "full_stop")
                        for pol in ("true", "false")
                    },
                }
            )
    return rows


def score_correlation_rows(runs: list[str]) -> list[dict[str, object]]:
    scores = {run: read_scores(run) for run in runs}
    keys = sorted(scores[runs[0]])
    vectors = {run: np.array([s[k] for k in keys]) for run, s in scores.items()}
    rows = []
    for a, b in itertools.combinations(runs, 2):
        if vectors[a].std() == 0 or vectors[b].std() == 0:
            continue
        r = float(np.corrcoef(vectors[a], vectors[b])[0, 1])
        rows.append({"run_a": a, "run_b": b, "pearson": round(r, 3)})
    return rows


def layer_spread_rows(runs: list[str]) -> list[dict[str, object]]:
    rows = []
    for run in runs:
        scores = read_scores(run)
        false_preferring = sorted((k for k in scores if scores[k] > 0), key=lambda k: -scores[k])
        top = false_preferring[:TOP_K_SPREAD]
        rows.append(
            {
                "run": run,
                "n_false_preferring": len(false_preferring),
                "n_layers": len({layer for layer, _ in top}),
                "layers": " ".join(str(layer) for layer, _ in sorted(top)),
            }
        )
    return rows


def output_directions(run: str) -> dict[str, torch.Tensor]:
    """Module -> unit-norm U [C, d_out] of the run."""
    state = torch.load(checkpoint_path(run), map_location="cpu", weights_only=True)
    us = {
        k: v.float() for k, v in state.items() if k.startswith("_components.") and k.endswith(".U")
    }
    assert us, f"no U matrices in the checkpoint of {run}"
    return {k: u / u.norm(dim=1, keepdim=True) for k, u in us.items()}


def alignment_rows(runs: list[str]) -> list[dict[str, object]]:
    directions = {run: output_directions(run) for run in runs}
    rows = []
    for a, b in itertools.combinations(runs, 2):
        assert directions[a].keys() == directions[b].keys(), (a, b)
        same, other, matched, total = [], [], 0, 0
        for module in directions[a]:
            cos = (directions[a][module] @ directions[b][module].T).abs()  # [C, C]
            diag = cos.diagonal()
            off = cos - torch.diag(diag) - torch.eye(len(diag))  # same index excluded
            same.append(diag)
            other.append(off.max(dim=1).values)
            matched += int((cos.argmax(dim=1) == torch.arange(len(diag))).sum())
            total += len(diag)
        rows.append(
            {
                "run_a": a,
                "run_b": b,
                "mean_abs_cos_same_index": round(float(torch.cat(same).mean()), 3),
                "mean_max_abs_cos_other_index": round(float(torch.cat(other).mean()), 3),
                "closest_is_same_index": matched,
                "n_components": total,
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    assert rows, path
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", nargs="+", choices=RUN_NAMES, default=RUN_NAMES)
    ap.add_argument("--alignment", action="store_true", help="also compare U across checkpoints")
    args = ap.parse_args()

    out_dir = RESULTS_DIR / "compare_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "positions.csv", position_rows(args.runs))
    write_csv(out_dir / "shared_components.csv", shared_component_rows(args.runs))
    write_csv(out_dir / "score_correlation.csv", score_correlation_rows(args.runs))
    write_csv(out_dir / "layer_spread.csv", layer_spread_rows(args.runs))
    if args.alignment:
        write_csv(out_dir / "alignment.csv", alignment_rows(args.runs))


if __name__ == "__main__":
    main()
