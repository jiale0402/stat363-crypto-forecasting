"""Plot full-period training and validation losses from the saved checkpoint summaries."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, FormatStrFormatter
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
    for ax, key, title in zip(axes, ["old","new"], ["Per-coin TCN", "Cross-coin TCN"]):
        lines(ax, df[df.version == key], "change")
        ax.set_title(title, pad=5)
        ax.set_xticks([1,2,3,4,5,6] if key == "old" else [1,2,3,4])
        if key == "old":
            ax.axhline(0, ls=":", color="#626262", lw=.8)
            ax.set_yticks([-6,-3,0,3])
        else:
            ax.set_yticks([-.5,-.4,-.3])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace("-","−")))
    axes[0].set_ylabel("MSE change (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(.54,1.03))
    fig.subplots_adjust(left=.11,right=.98,top=.76,bottom=.23,wspace=.4)
    fig.savefig(dest/"learning_curves.png",dpi=300)
    plt.close(fig)

    obj = pd.read_csv(source/"objective_loss.csv")
    # Separate vertical scales make the small validation trends visible in print.
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.02))
    panels = [
        ("Original MSE", "A. Per-coin networks trained with squared error", [1, 2, 3, 4, 5, 6], 3),
        ("Original Huber", "B. Per-coin networks trained with Huber loss", [1, 2, 3, 4, 5, 6], 3),
        ("Revised Huber", "C. Cross-coin network trained with Huber loss", [.25, .5, 1, 2, 3, 4], 5),
    ]
    handles = []
    for ax, (family, title, epochs, precision) in zip(axes, panels):
        validation_axis = ax.twinx()
        ax.set_title(title, loc="left", pad=5)
        for axis, (group, name, color, line, marker) in zip((ax, validation_axis), style):
            frame = obj[(obj.family == family) & (obj.segment == group)].sort_values("epoch")
            artist, = axis.plot(frame.epoch, frame.loss, color=color, ls=line, lw=1.8,
                                marker=marker, ms=4, label=name)
            lo, hi = frame.loss.min(), frame.loss.max()
            margin = (hi-lo)*.16
            axis.set_ylim(lo-margin, hi+margin)
            axis.set_yticks([lo,(lo+hi)/2,hi])
            axis.yaxis.set_major_formatter(FormatStrFormatter(f"%.{precision}f"))
            axis.tick_params(axis="y", colors=color, length=3, pad=3)
            side = "left" if group == "train" else "right"
            axis.spines[side].set_visible(True)
            axis.spines[side].set_color(color)
            axis.spines["right" if side=="left" else "left"].set_visible(False)
            if family == "Original MSE":
                handles.append(artist)
        ax.set_xticks(epochs if family != "Revised Huber" else [.25,1,2,3,4])
        ax.set_xticklabels(["¼", "1", "2", "3", "4"] if family == "Revised Huber" else [str(i) for i in epochs])
        ax.tick_params(axis="x", length=3, pad=2)
        ax.grid(axis="x", color="#e1e1e1", lw=.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Epoch")
    fig.legend(handles, ["Training loss (left axis)", "Validation loss (right axis)"],
               loc="upper center", bbox_to_anchor=(.5,1.01), ncol=2, frameon=False, columnspacing=1.3)
    fig.subplots_adjust(left=.115,right=.885,top=.882,bottom=.11,hspace=1.02)
    fig.savefig(dest/"objective_curves.png",dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--font", type=Path)
    opts = parser.parse_args()
    plot(opts.source, opts.destination, opts.font)
