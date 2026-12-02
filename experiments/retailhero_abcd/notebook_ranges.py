"""Plot the published five-seed X5 ranges using CPU-only notebook dependencies."""

import matplotlib.pyplot as plt
import numpy as np


def plot_ranges(table, configurations):
    """Plot evaluation min–max across seeds and paired intervals for same-model gains."""
    fig, axes = plt.subplots(
        len(configurations),
        2,
        squeeze=False,
        figsize=(11, 2.8 * len(configurations) + 0.6),
        layout="constrained",
        sharex=True,
        sharey="col",
    )
    colors = plt.get_cmap("tab20")
    for (model, configs), (scores, gains) in zip(configurations.items(), axes, strict=True):
        if not configs or len(configs) != len(set(configs)):
            raise ValueError(f"Choose one or more distinct configurations for {model}.")
        for i, c in enumerate(configs):
            group = table[(table.model == model) & (table.configuration == c)].sort_values("reach")
            if group.reach.tolist() != [0.1, 0.2, 0.3, 0.5]:
                raise ValueError(f"Expected all four reach values for {model} {c}.")
            x = group.reach.to_numpy() * 100
            # Separate whiskers at a shared budget, preserving the four labeled reach positions.
            offset = 2.2 * ((i + 0.5) / len(configs) - 0.5)
            x = x + offset
            color = "#555555" if c == "Original" else colors((2 * i) % 20 + (i // 10))
            label = "Baseline" if c == "Original" else c
            scores.vlines(x, group.seed_min, group.seed_max, color=color, lw=2)
            scores.scatter(np.tile(x, 2), np.r_[group.seed_min, group.seed_max], marker="_", color=color)
            scores.plot(x, group["mean"], "o-", ms=4, lw=1, color=color, label=label)
            if c != "Original":
                gains.vlines(x, group.gain_low_95, group.gain_high_95, color=color, lw=2)
                gains.scatter(
                    np.tile(x, 2), np.r_[group.gain_low_95, group.gain_high_95], marker="_", color=color
                )
                gains.plot(x, group.gain, "o-", ms=4, lw=1, color=color)
        gains.axhline(0, color="#555555", ls="--", lw=1)
        scores.set_ylabel(f"{model}\nBuyers / 1,000 SMS")
        scores.legend(fontsize=8, ncol=min(len(configs), 5))
        for ax in (scores, gains):
            ax.set_xticks([10, 20, 30, 50], ["10%", "20%", "30%", "50%"])
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_title("Historical evaluation yield · five-seed min–max")
    axes[0, 1].set_title("Gain over Baseline · paired 95% interval")
    for ax in axes[-1]:
        ax.set_xlabel("SMS reach")
    return fig
