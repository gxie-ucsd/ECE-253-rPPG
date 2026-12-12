import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from rppg.common import RESULTS, read_csv

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e7e6e2", "#ffffff"
MOTION_NAMES = {"M1": "M1 Operator-held", "M2": "M2 Paced sway", "M3": "M3 Selfie"}
LIGHT_NAMES = {"L1": "L1: Uniform flicker", "L2": "L2: Half-face flicker"}
MOTION_RUNS = [("original", "Unprocessed", "#eb6834"), ("sift", "SIFT", "#00b894"),
               ("sift+lightreg", "SIFT + Motion Reg.", "#008a17"), ("ecc", "ECC", "#257de0"),
               ("ecc+lightreg", "ECC + Motion Reg.", "#e24d8b")]
ILLUM_RUNS = [("original", "Unprocessed", "#eb6834"), ("ecc+localrgb", "ECC + Local RGB Eq.", "#00b894"),
              ("ecc+localrgb+lightreg", "ECC + Local RGB Eq. + Motion Reg.", "#008a17")]
FACE_METHODS = [("Unprocessed", "#eb6834"), ("Global RGB", "#e24d8b"), ("Local RGB", "#00b894")]
OUTCOMES = [("ok", "Within 5 bpm", "#257de0"), ("motion", "At head-motion rate", "#e24d8b"),
            ("flicker", "At flicker rate", "#f2a600"), ("other", "Other error", "#c9c7c1")]

plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.labelcolor": INK2, "font.family": "sans-serif"})


def style(ax, grid_axis="y"):
    ax.set_facecolor(SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=0)


def bars(ax, groups, series, ymax, decimals=0, dot=14, font=9.5):
    w = 0.8 / len(series)
    for gi, (_, vals_for) in enumerate(groups):
        for si, (key, _, colour) in enumerate(series):
            v = np.array(vals_for(key))
            x = gi - 0.4 + w * (si + 0.5)
            ax.bar(x, v.mean(), width=w * 0.92, color=colour, linewidth=0, zorder=2)
            ax.scatter(np.full(len(v), x), v, s=dot, facecolor=SURF, edgecolor=INK, linewidth=0.8, zorder=3)
            ax.text(x, max(v.mean(), v.max()) + ymax * 0.015, f"{v.mean():.{decimals}f}", ha="center", va="bottom",
                    fontsize=font, color=INK, zorder=4)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("MAE (bpm)")
    style(ax)
    h = [Patch(facecolor=c, label=l) for _, l, c in series]
    h.append(Line2D([], [], marker="o", ls="", markerfacecolor=SURF, markeredgecolor=INK, label="Each video clip"))
    ax.legend(handles=h, ncol=len(h), frameon=False, loc="lower left",
              fontsize=10.5, bbox_to_anchor=(0, 1.02))


def header(fig, title, note, top):
    fig.subplots_adjust(top=top)
    fig.text(0.01, 0.995, title, ha="left", va="top", color=INK, fontsize=16, fontweight="bold")
    if note:
        fig.text(0.01, 0.995 - 0.045 * 8.6 / fig.get_figheight(), note, ha="left", va="top", color=INK2, fontsize=11)


def save(fig, name):
    fig.savefig(RESULTS / name, dpi=150, facecolor=SURF, bbox_inches="tight")
    plt.close(fig)
    print(RESULTS / name)


def outcome_figure(groups, series, title, note, name):
    fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups) + 2.4, 0.55 * len(series) + 1.9),
                             facecolor=SURF, sharey=True)
    seen = set()
    for ax, (gname, vals_for) in zip(axes, groups):
        for y, (key, label, _) in enumerate(series):
            left = 0.0
            for k, _, colour in OUTCOMES:
                v = float(np.mean(vals_for(key, f"pct_{k}")))
                if v > 0:
                    seen.add(k)
                ax.barh(y, v, left=left, height=0.72, color=colour, edgecolor=SURF, linewidth=2, zorder=2)
                if v >= 9:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=9.5,
                            color="#ffffff" if k in ("ok", "motion") else INK, zorder=3)
                left += v
        ax.set_xlim(0, 100)
        ax.set_ylim(len(series) - 0.5, -0.5)
        ax.set_yticks(range(len(series)), [label for _, label, _ in series])
        ax.set_title(gname, color=INK, fontsize=12.5, loc="left")
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        style(ax, grid_axis="x")
        ax.spines["left"].set_visible(False)
    fig.legend(handles=[Patch(facecolor=c, label=l) for k, l, c in OUTCOMES if k in seen], ncol=4, frameon=False,
               loc="upper left", bbox_to_anchor=(0.01, 0.0), fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    header(fig, title, note, fig.subplotpars.top)
    save(fig, name)


def clip_groups(rows, light):
    clips = sorted({r["clip"] for r in rows if r["clip"][4:6] in MOTION_NAMES and r["clip"][7:9] == light})
    groups = [(name, [c for c in clips if c[4:6] == m]) for m, name in MOTION_NAMES.items()]
    return groups + [(f"All {len(clips)} clips", clips)]


def value_groups(rows, light, col=None):
    idx = {(r["clip"], r["run"]): r for r in rows}
    if col:
        return [(g, lambda run, cs=cs: [float(idx[(c, run)][col]) for c in cs]) for g, cs in clip_groups(rows, light)]
    return [(g, lambda run, k, cs=cs: [float(idx[(c, run)][k]) for c in cs]) for g, cs in clip_groups(rows, light)]


def main():
    rows = read_csv(RESULTS / "per_clip.csv")

    fig, ax = plt.subplots(figsize=(13, 5.3), facecolor=SURF)
    bars(ax, value_groups(rows, "L0", "mae"), MOTION_RUNS, 60)
    header(fig, "HR Estimation Performance on Motion Only Scenarios (Static Lighting),\n"
                "with and without motion regression. (Lower bar is better)", None, 0.79)
    save(fig, "motion_only_mae.png")
    outcome_figure(value_groups(rows, "L0"), MOTION_RUNS,
                   "HR estimator error breakdown: correct prediction, head motion nuisance signal, or true error",
                   "Sliding 10 s windows, mean over clips. (More blue = better performance)", "motion_only_outcomes.png")

    for lv in ("L1", "L2"):
        fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=SURF)
        bars(ax, value_groups(rows, lv, "mae"), ILLUM_RUNS, 60)
        header(fig, f"HR Estimation Performance on Motion + Illumination Scenarios ({LIGHT_NAMES[lv]}),\n"
                    "with and without motion regression. (Lower bar is better)", None, 0.78)
        save(fig, f"motion_illum_{lv}_mae.png")
        outcome_figure(value_groups(rows, lv), ILLUM_RUNS,
                       "HR estimator error breakdown: correct prediction, head motion nuisance signal, "
                       "flicker nuisance signal, or true error",
                       f"{LIGHT_NAMES[lv]}. Sliding 10 s windows, mean over clips. (More blue = better performance)",
                       f"motion_illum_{lv}_outcomes.png")

    face = read_csv(RESULTS / "still_face_per_clip.csv")
    groups = [(name, lambda m, lv=lv: [float(r["mae"]) for r in face if r["method"] == m and r["level"] in lv])
              for name, lv in (("L1: Uniform flicker", ("L1",)), ("L2: Half-face flicker", ("L2",)),
                               ("All 6 clips", ("L1", "L2")))]
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=SURF)
    bars(ax, groups, [(m, m, c) for m, c in FACE_METHODS], 40, decimals=1, dot=16, font=10)
    header(fig, "HR Estimation Performance on Illumination Artifact Scenarios (No Motion),\n"
                "with and without illumination correction. (Lower bar is better)", None, 0.78)
    save(fig, "still_face_mae.png")


if __name__ == "__main__":
    main()
