"""Plot full-period training and validation losses from the saved checkpoint summaries."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import pandas as pd


def plot(source, dest, font=None):
    if font is not None:
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = "serif"
    plt.rcParams.update({"font.size":12, "axes.titlesize":12, "axes.labelsize":12,
                         "xtick.labelsize":12, "ytick.labelsize":12, "legend.fontsize":12,
                         "axes.spines.top":False, "axes.spines.right":False})
    dest.mkdir(parents=True, exist_ok=True)
    style = [("train", "Training", "#184f65", "-", "o"), ("validation", "Validation", "#9a4322", "--", "s")]
    def lines(ax, frame, value):
        for group, name, color, line, marker in style:
            rows = frame[frame.segment == group].sort_values("epoch")
            ax.plot(rows.epoch, rows[value], label=name, color=color, ls=line, lw=1.6,
                    marker=marker, ms=4, clip_on=False)
        ax.yaxis.grid(True, color="#dddddd", lw=.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch")
        ax.tick_params(axis="both", length=3, pad=3)
    df = pd.read_csv(source/"relative_mse.csv")
    df["change"] = 100*(df.mse_ratio-1)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.65))
    for ax, key, title in zip(axes, ["old","new"], ["Asset-specific TCN", "Shared TCN"]):
        lines(ax, df[df.version == key], "change")
        ax.set_title(title, pad=5)
        ax.set_xticks([1,2,3,4,5,6] if key == "old" else [1,2,3,4])
        if key == "old":
            ax.axhline(0, ls=":", color="#626262", lw=.8)
            ax.set_yticks([-6,-3,0,3])
        else:
            ax.set_yticks([-.5,-.4,-.3])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    axes[0].set_ylabel("MSE change (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.54,1.03))
    fig.subplots_adjust(left=.11,right=.98,top=.76,bottom=.23,wspace=.4)
    fig.savefig(dest/"learning_curves.png",dpi=300)
    plt.close(fig)

    obj = pd.read_csv(source/"objective_loss.csv")
    fig, axes = plt.subplots(1,3,figsize=(6.4,2.85))
    for ax, fam, title in zip(axes,["Original MSE","Original Huber","Revised Huber"],
                               ["Original MSE","Original Huber","Shared Huber"]):
        lines(ax,obj[obj.family == fam],"loss")
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_title(title,pad=6)
        ax.set_xticks([1,3,6] if fam != "Revised Huber" else [1,2,4])
    axes[0].set_ylabel("Mean loss")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.54,1))
    fig.subplots_adjust(left=.105,right=.98,top=.74,bottom=.22,wspace=.45)
    fig.savefig(dest/"objective_curves.png",dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--font", type=Path)
    opts = parser.parse_args()
    plot(opts.source, opts.destination, opts.font)
