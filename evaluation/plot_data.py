#!/usr/bin/env python3
"""Figure of the on-site recordings: CSI amplitude of the 64 subcarriers over time for one recording of each class.
Output: evaluation/results/csi_examples.png"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "ai" / "data" / "raw"
EXAMPLES = [("NORMAL (lying still)", "NORMAL_1778948845_300samples.npy", 100),
            ("MOVE (moving on the sofa)", "MOVE_1778949168_45samples.npy", None),
            ("FALL (falling off the sofa)", "FALL_1778949316_45samples.npy", None)]


def main():
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.8), constrained_layout=True, sharey=True)
    for ax, (title, name, n) in zip(axs, EXAMPLES):
        x = np.load(DATA / name)[:n]
        t = np.arange(len(x)) / 20.0
        im = ax.imshow(x.T, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=20,
                       extent=[0, t[-1] + 0.05, -0.5, 63.5], interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("Subcarrier", fontsize=8)
    fig.colorbar(im, ax=axs, shrink=0.9, label="Amplitude").ax.tick_params(labelsize=7)
    out = REPO / "evaluation" / "results" / "csi_examples.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    main()
