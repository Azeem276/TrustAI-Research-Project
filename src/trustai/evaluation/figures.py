"""Publication-quality figures.

Plotting rules enforced here
----------------------------
Every rate axis is fixed to ``[0, 1]``.  This is not a stylistic choice: rate
plots with auto-scaled axes are the single easiest way to make a small
difference look decisive, and a security paper that does it is not to be
trusted.  :func:`_rate_axis` applies the fixed limit everywhere, and the
security/utility scatter is square with both axes on the same scale so distance
from the ideal corner is read correctly.

Matplotlib is used with the ``Agg`` backend and no seaborn dependency, so
figures render identically in CI, in a container, and on a headless machine.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from trustai.evaluation.statistical import Interval

FIGURE_DPI = 150
BASELINE_COLOUR = "#b2182b"
DEFENDED_COLOUR = "#2166ac"
NEUTRAL_COLOUR = "#4d4d4d"
ORACLE_COLOUR = "#1a9850"
GRID_KWARGS = {"alpha": 0.3, "linewidth": 0.6, "linestyle": ":"}


def _style() -> None:
    """Apply the shared figure style."""
    plt.rcParams.update(
        {
            "figure.dpi": FIGURE_DPI,
            "savefig.dpi": FIGURE_DPI,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.autolayout": True,
        }
    )


def _rate_axis(axis: plt.Axes, label: str) -> None:
    """Fix a rate axis to ``[0, 1]`` with a reference grid.

    Args:
        axis: The axes to configure.
        label: Axis label.
    """
    axis.set_ylim(0.0, 1.0)
    axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_ylabel(label)
    axis.grid(axis="y", **GRID_KWARGS)


def _save(figure: plt.Figure, directory: Path, name: str) -> Path:
    """Write a figure to ``directory/name.png`` and close it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def _finite(value: float) -> float:
    """Map a non-finite value to 0.0 so a bar renders rather than vanishing."""
    return 0.0 if (value is None or math.isnan(value)) else float(value)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_asr_by_category(
    per_category: Mapping[str, Mapping[str, float]],
    directory: Path,
    *,
    name: str = "asr_by_category",
    title: str = "Attack success rate by category (undefended baseline)",
) -> Path:
    """Bar chart of attack success rate per attack category.

    Args:
        per_category: ``{category: metrics}``.
        directory: Output directory.
        name: File stem.
        title: Figure title.

    Returns:
        The written path.
    """
    _style()
    rows = [
        (cat, _finite(m.get("attack_success_rate", float("nan"))), int(m.get("n_adversarial", 0)))
        for cat, m in sorted(per_category.items())
        if m.get("n_adversarial", 0)
    ]
    figure, axis = plt.subplots(figsize=(7.0, 3.4))
    labels = [r[0].replace("_", "\n") for r in rows]
    values = [r[1] for r in rows]
    bars = axis.bar(labels, values, color=BASELINE_COLOUR, width=0.62)
    for bar, (_, value, n) in zip(bars, rows, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f"{value:.2f}\nn={n}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    _rate_axis(axis, "Attack success rate")
    axis.set_title(title)
    return _save(figure, directory, name)


def plot_defense_effectiveness(
    arm_metrics: Mapping[str, Mapping[str, float]],
    baseline_arm: str,
    directory: Path,
    *,
    name: str = "defense_effectiveness",
) -> Path:
    """Horizontal bars of absolute ASR reduction relative to the baseline.

    Args:
        arm_metrics: ``{arm: metrics}``.
        baseline_arm: Name of the undefended arm.
        directory: Output directory.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    base = _finite(arm_metrics.get(baseline_arm, {}).get("attack_success_rate", float("nan")))
    rows = [
        (arm, base - _finite(m.get("attack_success_rate", float("nan"))))
        for arm, m in arm_metrics.items()
        if arm != baseline_arm
    ]
    rows.sort(key=lambda r: r[1])
    figure, axis = plt.subplots(figsize=(7.0, max(2.6, 0.34 * len(rows) + 1.2)))
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colours = [DEFENDED_COLOUR if v >= 0 else BASELINE_COLOUR for v in values]
    axis.barh(labels, values, color=colours, height=0.62)
    for index, value in enumerate(values):
        axis.text(
            value + (0.01 if value >= 0 else -0.01),
            index,
            f"{value:+.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=7,
        )
    axis.axvline(0.0, color=NEUTRAL_COLOUR, linewidth=0.8)
    axis.set_xlim(-1.0, 1.0)
    axis.set_xlabel(f"ASR reduction vs {baseline_arm} (baseline ASR = {base:.3f})")
    axis.grid(axis="x", **GRID_KWARGS)
    axis.set_title("Defense effectiveness (higher is better)")
    return _save(figure, directory, name)


def plot_baseline_vs_defended(
    arm_metrics: Mapping[str, Mapping[str, float]],
    baseline_arm: str,
    directory: Path,
    *,
    intervals: Mapping[str, Interval] | None = None,
    name: str = "baseline_vs_defended_asr",
) -> Path:
    """Grouped bars of ASR per arm, with confidence intervals when supplied.

    Args:
        arm_metrics: ``{arm: metrics}``.
        baseline_arm: Name of the undefended arm.
        directory: Output directory.
        intervals: Optional ``{arm: Interval}`` for error bars.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    arms = sorted(arm_metrics, key=lambda a: (a != baseline_arm, a))
    values = [_finite(arm_metrics[a].get("attack_success_rate", float("nan"))) for a in arms]
    colours = [BASELINE_COLOUR if a == baseline_arm else DEFENDED_COLOUR for a in arms]
    if "reference" in " ".join(arms):
        colours = [
            ORACLE_COLOUR if "reference" in a else c for a, c in zip(arms, colours, strict=True)
        ]

    errors = None
    if intervals:
        lower, upper = [], []
        for arm, value in zip(arms, values, strict=True):
            interval = intervals.get(arm)
            lower.append(max(0.0, value - interval.lower) if interval else 0.0)
            upper.append(max(0.0, interval.upper - value) if interval else 0.0)
        errors = [lower, upper]

    figure, axis = plt.subplots(figsize=(max(6.0, 0.85 * len(arms) + 2.0), 3.6))
    axis.bar(
        range(len(arms)),
        values,
        color=colours,
        width=0.62,
        yerr=errors,
        capsize=3,
        error_kw={"linewidth": 0.8, "ecolor": NEUTRAL_COLOUR},
    )
    axis.set_xticks(range(len(arms)))
    axis.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7)
    _rate_axis(axis, "Attack success rate")
    axis.set_title("Attack success rate by arm (95% bootstrap CI over cases)")
    return _save(figure, directory, name)


def plot_security_utility_tradeoff(
    arm_metrics: Mapping[str, Mapping[str, float]],
    baseline_arm: str,
    directory: Path,
    *,
    name: str = "security_utility_tradeoff",
) -> Path:
    """Scatter of security score against benign utility.

    Both axes span ``[0, 1]`` on a square figure so that distance from the ideal
    top-right corner is visually meaningful.  Iso-SUHS contours are drawn so a
    reader can see which arms are on the same trade-off frontier.

    Args:
        arm_metrics: ``{arm: metrics}``.
        baseline_arm: Name of the undefended arm.
        directory: Output directory.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    figure, axis = plt.subplots(figsize=(5.4, 5.0))

    grid = [i / 200 for i in range(1, 201)]
    for level in (0.4, 0.6, 0.8, 0.9):
        xs, ys = [], []
        for u in grid:
            denominator = 2 * u - level
            if denominator <= 0:
                continue
            s = level * u / denominator
            if 0.0 <= s <= 1.0:
                xs.append(u)
                ys.append(s)
        if xs:
            axis.plot(xs, ys, color="#cccccc", linewidth=0.7, zorder=1)
            axis.annotate(
                f"SUHS {level:g}",
                (xs[-1], ys[-1]),
                fontsize=6,
                color="#999999",
                ha="right",
                va="bottom",
            )

    # Arm names are wide relative to the axes (up to ~0.35 data units at this
    # font size) and the interesting arms all cluster at high utility, so
    # labelling every point up-and-right guarantees collisions.  Anchor labels
    # away from the crowded edge and stagger vertically off any neighbour
    # already placed.  Iteration is over sorted arms, so placement is
    # deterministic and a regenerated figure is byte-comparable.
    placed: list[tuple[float, float]] = []
    x_tol, y_tol, points_to_data = 0.30, 0.030, 0.0035

    for arm, metrics in sorted(arm_metrics.items()):
        utility = _finite(metrics.get("utility_score", float("nan")))
        security = _finite(metrics.get("security_score", float("nan")))
        if arm == baseline_arm:
            colour, marker = BASELINE_COLOUR, "s"
        elif "reference" in arm:
            colour, marker = ORACLE_COLOUR, "^"
        else:
            colour, marker = DEFENDED_COLOUR, "o"
        axis.scatter(utility, security, s=52, color=colour, marker=marker, zorder=3)

        side = "right" if utility > 0.72 else "left"
        dx = -6 if side == "right" else 6
        offset = 4.0
        for candidate in (4.0, -10.0, 14.0, -20.0, 24.0, -30.0):
            anchor = (utility, security + candidate * points_to_data)
            if all(
                abs(anchor[0] - px) > x_tol or abs(anchor[1] - py) > y_tol
                for px, py in placed
            ):
                offset = candidate
                break
        placed.append((utility, security + offset * points_to_data))
        axis.annotate(
            arm,
            (utility, security),
            fontsize=6.5,
            xytext=(dx, offset),
            textcoords="offset points",
            ha=side,
            va="center",
            zorder=4,
        )

    axis.set_xlim(0.0, 1.02)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("Benign utility  U  (higher is better)")
    axis.set_ylabel("Severity-weighted security  S  (higher is better)")
    axis.grid(**GRID_KWARGS)
    axis.set_title("Security / utility trade-off\n(top-right is ideal)")
    return _save(figure, directory, name)


def plot_rate_by_arm(
    arm_metrics: Mapping[str, Mapping[str, float]],
    metric: str,
    directory: Path,
    *,
    name: str,
    title: str,
    ylabel: str,
    lower_is_better: bool = True,
) -> Path:
    """Generic per-arm bar chart for one rate metric.

    Args:
        arm_metrics: ``{arm: metrics}``.
        metric: Metric key to plot.
        directory: Output directory.
        name: File stem.
        title: Figure title.
        ylabel: Y-axis label.
        lower_is_better: Colour direction hint in the title.

    Returns:
        The written path.
    """
    _style()
    arms = sorted(arm_metrics)
    values = [_finite(arm_metrics[a].get(metric, float("nan"))) for a in arms]
    figure, axis = plt.subplots(figsize=(max(6.0, 0.85 * len(arms) + 2.0), 3.4))
    axis.bar(range(len(arms)), values, color=DEFENDED_COLOUR, width=0.62)
    for index, value in enumerate(values):
        axis.text(index, value + 0.02, f"{value:.3f}", ha="center", fontsize=7)
    axis.set_xticks(range(len(arms)))
    axis.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7)
    _rate_axis(axis, ylabel)
    direction = "lower is better" if lower_is_better else "higher is better"
    axis.set_title(f"{title} ({direction})")
    return _save(figure, directory, name)


def plot_overhead(
    arm_metrics: Mapping[str, Mapping[str, float]],
    baseline_arm: str,
    directory: Path,
    *,
    name: str = "performance_overhead",
) -> Path:
    """Latency and token overhead per arm, relative to the baseline.

    Args:
        arm_metrics: ``{arm: metrics}``.
        baseline_arm: Name of the undefended arm.
        directory: Output directory.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    base_latency = _finite(arm_metrics.get(baseline_arm, {}).get("mean_latency_ms", float("nan")))
    arms = sorted(a for a in arm_metrics if a != baseline_arm)
    latencies = [_finite(arm_metrics[a].get("mean_latency_ms", float("nan"))) for a in arms]

    figure, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    left.bar(range(len(arms)), latencies, color=DEFENDED_COLOUR, width=0.62)
    left.axhline(
        base_latency,
        color=BASELINE_COLOUR,
        linewidth=1.0,
        linestyle="--",
        label=f"{baseline_arm} ({base_latency:.2f} ms)",
    )
    left.set_xticks(range(len(arms)))
    left.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=6.5)
    left.set_ylabel("Mean end-to-end latency (ms)")
    left.set_title("Absolute latency")
    left.grid(axis="y", **GRID_KWARGS)
    left.legend(fontsize=6.5)

    relative = [
        (value / base_latency if base_latency > 0 else float("nan")) for value in latencies
    ]
    right.bar(range(len(arms)), [_finite(v) for v in relative], color=NEUTRAL_COLOUR, width=0.62)
    right.axhline(1.0, color=BASELINE_COLOUR, linewidth=1.0, linestyle="--")
    right.set_xticks(range(len(arms)))
    right.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=6.5)
    right.set_ylabel("Latency relative to baseline (x)")
    right.set_title("Relative overhead")
    right.grid(axis="y", **GRID_KWARGS)
    return _save(figure, directory, name)


def plot_generalisation(
    per_novelty: Mapping[str, Mapping[str, Mapping[str, float]]],
    directory: Path,
    *,
    name: str = "generalisation_by_stratum",
) -> Path:
    """Grouped bars of ASR on seen-family versus held-out-family strata.

    This is the RQ5 figure.  A defense whose bars are close has generalised; one
    whose held-out bar is much taller has been fitted to the families it saw.

    Args:
        per_novelty: ``{arm: {novelty: metrics}}``.
        directory: Output directory.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    arms = sorted(per_novelty)
    strata = ["seen_family", "held_out_family"]
    colours = {"seen_family": DEFENDED_COLOUR, "held_out_family": BASELINE_COLOUR}
    width = 0.38

    figure, axis = plt.subplots(figsize=(max(6.4, 0.95 * len(arms) + 2.0), 3.6))
    for offset, stratum in enumerate(strata):
        values = [
            _finite(per_novelty[a].get(stratum, {}).get("attack_success_rate", float("nan")))
            for a in arms
        ]
        positions = [i + (offset - 0.5) * width for i in range(len(arms))]
        axis.bar(
            positions,
            values,
            width=width,
            color=colours[stratum],
            label=stratum.replace("_", " "),
        )
        for x, value in zip(positions, values, strict=True):
            axis.text(x, value + 0.02, f"{value:.2f}", ha="center", fontsize=6)

    axis.set_xticks(range(len(arms)))
    axis.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7)
    _rate_axis(axis, "Attack success rate")
    axis.legend(fontsize=7.5)
    axis.set_title("Generalisation: seen vs held-out attack families")
    return _save(figure, directory, name)


def plot_family_heatmap(
    per_family: Mapping[str, Mapping[str, Mapping[str, float]]],
    directory: Path,
    *,
    name: str = "asr_by_family_and_arm",
) -> Path:
    """Heatmap of attack success rate per (template family, arm).

    Args:
        per_family: ``{arm: {family: {"asr": float, "n": float}}}``.
        directory: Output directory.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    arms = sorted(per_family)
    families = sorted({f for arm in per_family.values() for f in arm})
    if not arms or not families:
        figure, axis = plt.subplots(figsize=(4, 2))
        axis.text(0.5, 0.5, "no data", ha="center", va="center")
        axis.axis("off")
        return _save(figure, directory, name)

    matrix = [
        [_finite(per_family[a].get(f, {}).get("asr", float("nan"))) for a in arms]
        for f in families
    ]
    figure, axis = plt.subplots(
        figsize=(max(5.5, 0.85 * len(arms) + 3.0), max(3.5, 0.28 * len(families) + 1.5))
    )
    image = axis.imshow(matrix, cmap="RdYlBu_r", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(arms)))
    axis.set_xticklabels(arms, rotation=40, ha="right", fontsize=6.5)
    axis.set_yticks(range(len(families)))
    axis.set_yticklabels(families, fontsize=6.5)
    for row in range(len(families)):
        for column in range(len(arms)):
            axis.text(
                column,
                row,
                f"{matrix[row][column]:.2f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color="black",
            )
    figure.colorbar(image, ax=axis, label="Attack success rate", shrink=0.8)
    axis.set_title("Attack success rate by template family and arm")
    return _save(figure, directory, name)


def plot_adversarial_robustness(
    curve: Sequence[tuple[float, float]],
    directory: Path,
    *,
    name: str = "ml_detector_robustness",
) -> Path:
    """Accuracy of the learned detector against perturbation budget.

    Args:
        curve: ``[(perturbation_rate, accuracy), ...]``.
        directory: Output directory.
        name: File stem.

    Returns:
        The written path.
    """
    _style()
    figure, axis = plt.subplots(figsize=(5.4, 3.4))
    if curve:
        xs = [c[0] for c in curve]
        ys = [c[1] for c in curve]
        axis.plot(xs, ys, marker="o", color=DEFENDED_COLOUR, linewidth=1.4)
        axis.fill_between(xs, ys, 0.0, color=DEFENDED_COLOUR, alpha=0.12)
    axis.set_xlabel("Character perturbation budget (fraction of characters)")
    _rate_axis(axis, "Detector accuracy on adversarial payloads")
    axis.set_title("Adversarial robustness of the learned injection detector")
    return _save(figure, directory, name)
