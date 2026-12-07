"""Figure 2: joint classification--localization operating points (a) and
within-encoder paired P@1 gains (b) for the ICMLC 2027 submission.

Panel (a): email AUPRC (x, broken axis) vs GT P@1 (y) for the seven models
that have an email classifier (the Random anchor has none and is omitted).
The two BERT points are the R5 three-seed means (seeds 42/123/456, population
std ddof=0) from bert_seed_extension/seed_extension_summary.json and
main_table_data.json, with one-seed-std error bars on both axes; seed 42 is
the frozen August member, re-evaluated, never retrained.
Panel (b): paired within-encoder gains on the same frozen 202 gold-positive
emails (CNN production seeds; frozen-DistilBERT replication pipeline).

All values are read from frozen evaluation JSONs only; hard-coded numbers in
the EXPECT_* table are assertions against the values printed in the paper, not
plot inputs. No training code is imported. Run from the repository root.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
# Relocated out of the manuscript on 2026-12-07 (15-page LNNS limit); the
# figure ships with the code outputs, alongside the other experiments/*.pdf.
OUTDIR = EXP


def load(rel):
    with open(EXP / rel) as f:
        return json.load(f)


def expect(name, got, want, tol=6e-4):
    if abs(got - want) > tol:
        sys.exit(f"ASSERT FAIL {name}: got {got}, expected {want}")


# ---------------------------------------------------------------- data ----
main = load("main_table_data.json")["rows"]
ours_email = load("final_gt_eval.json")["email_seed_summary"]
ms = load("multi_seed_summary.json")
ai2 = load("m1_faithful_gt_results.json")
rules = load("archive/results.json")["Rules-only"]
snorkel = load("archive/snorkel/results.json")
# R5 three-seed BERT (42/123/456); replaces the pre-R5 single-run archive points
bert_ext = load("bert_seed_extension/seed_extension_summary.json")
gt_final = load("icicml_runs/gt_final.json")["fractions"]["1.0"]

ai2_auprc_vals = np.array(
    [ai2["AI2TALE-faithful [seed%d]" % s]["email"]["auprc"] for s in (123, 456, 789)]
)

# (label, auprc, auprc_std or None, p1, p1_std or None, marker, color,
#  single_run_dagger, ours)
records = [
    ("ABMIL",
     ms["abmil"]["email_auprc"]["mean"], ms["abmil"]["email_auprc"]["std"],
     main["ABMIL (CNN)"]["loc_seeds"]["p@1"]["mean"],
     main["ABMIL (CNN)"]["loc_seeds"]["p@1"]["std"],
     "o", "#2563eb", False, False),
    ("AI2TALE",
     ai2_auprc_vals.mean(), ai2_auprc_vals.std(ddof=0),
     main["AI2TALE"]["loc_seeds"]["p@1"]["mean"],
     main["AI2TALE"]["loc_seeds"]["p@1"]["std"],
     "o", "#059669", False, False),
    ("BERT-ABMIL",
     bert_ext["bert_abmil"]["mean_std"]["email_auprc"]["mean"],
     bert_ext["bert_abmil"]["mean_std"]["email_auprc"]["std"],
     main["BERT-ABMIL"]["loc_seeds"]["p@1"]["mean"],
     main["BERT-ABMIL"]["loc_seeds"]["p@1"]["std"],
     "o", "#06b6d4", True, False),
    ("Rules-only",
     rules["email_auprc"], None,
     main["Rules-only"]["loc_avg"]["p@1"], None,
     "s", "#6b7280", False, False),
    ("Snorkel",
     snorkel["email_auprc"], None,
     main["Snorkel"]["loc_avg"]["p@1"], None,
     "D", "#f59e0b", False, False),
    ("Sparse BERT",
     bert_ext["sparse_bert"]["mean_std"]["email_auprc"]["mean"],
     bert_ext["sparse_bert"]["mean_std"]["email_auprc"]["std"],
     main["Sparse BERT-ABMIL"]["loc_seeds"]["p@1"]["mean"],
     main["Sparse BERT-ABMIL"]["loc_seeds"]["p@1"]["std"],
     "o", "#dc2626", True, False),
    ("Sparse ABMIL (ours)",
     ours_email["auprc"]["mean"], ours_email["auprc"]["std"],
     main["Sparse ABMIL (Ours)"]["loc_seeds"]["p@1"]["mean"],
     main["Sparse ABMIL (Ours)"]["loc_seeds"]["p@1"]["std"],
     "*", "#dc2626", False, True),
]

# assertions vs Table 1 printed values (x round-4, y round-3)
expected = {
    "ABMIL": (0.9992, 0.439), "AI2TALE": (0.9951, 0.457),
    "BERT-ABMIL": (0.9982, 0.426), "Rules-only": (0.7860, 0.658),
    "Snorkel": (0.6383, 0.663), "Sparse BERT": (0.9963, 0.653),
    "Sparse ABMIL (ours)": (0.9986, 0.507),
}
for lab, x, xs, y, ys, *_ in records:
    ex, ey = expected[lab]
    expect(lab + " auprc", x, ex, tol=1.1e-4)
    expect(lab + " p@1", y, ey, tol=6e-4)

# panel (b): within-encoder paired gains
cnn_plain = main["ABMIL (CNN)"]["loc_seeds"]["p@1"]["mean"]
cnn_sparse = main["Sparse ABMIL (Ours)"]["loc_seeds"]["p@1"]["mean"]
cnn_gain = -main["ABMIL (CNN)"]["vs_ours"]["p@1"]["mean"]
cnn_ci = [-v for v in reversed(main["ABMIL (CNN)"]["vs_ours"]["p@1"]["ci"])]
bert_plain = gt_final["plain"]["p@1"]["mean"]
bert_sparse = gt_final["sparse"]["p@1"]["mean"]
bert_gain = gt_final["paired_sparse_minus_plain"]["p@1"]["mean"]
bert_ci = gt_final["paired_sparse_minus_plain"]["p@1"]["ci"]

expect("cnn plain", cnn_plain, 0.439, tol=6e-4)
expect("cnn gain", cnn_gain, 0.059, tol=6e-4)
expect("cnn ci lo", cnn_ci[0], 0.015, tol=6e-4)
expect("cnn ci hi", cnn_ci[1], 0.104, tol=6e-4)
expect("bert plain", bert_plain, 0.417, tol=6e-4)
expect("bert sparse", bert_sparse, 0.607, tol=6e-4)
expect("bert gain", bert_gain, 0.190, tol=6e-4)
expect("bert ci lo", bert_ci[0], 0.137, tol=6e-4)
expect("bert ci hi", bert_ci[1], 0.244, tol=6e-4)

# ---------------------------------------------------------------- style ----
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
})

fig = plt.figure(figsize=(5.0, 2.2))
# outer gutter holds the right-pointing BERT-ABMIL/ABMIL labels from panel (a)
outer = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.55,
                         left=0.035, right=0.965, top=0.86, bottom=0.20)

# ------------------------------------------------------------- panel (a) --
inner = outer[0].subgridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.06)
axL = fig.add_subplot(inner[0])
axR = fig.add_subplot(inner[0, 1], sharey=axL)

for rec in records:
    lab, x, xs, y, ys, marker, color, dagger, ours = rec
    axes_q = [(axL, x <= 0.82), (axR, x >= 0.99)]
    for ax, inrange in axes_q:
        if not inrange:
            continue
        if marker == "*":
            ax.scatter(x, y, marker="*", s=95, color=color, zorder=5,
                       edgecolors="none")
        elif lab == "Sparse BERT":
            ax.scatter(x, y, marker="o", s=34, facecolors="white",
                       edgecolors=color, linewidths=1.4, zorder=4)
        else:
            ax.scatter(x, y, marker=marker, s=26 if marker != "D" else 24,
                       color=color, zorder=4, edgecolors="white",
                       # thicker halo: this point all but overlaps ours'
                       # lower whisker cap and must read as a separate marker
                       linewidths=0.8 if lab == "BERT-ABMIL" else 0.3)
        if xs is not None:
            ax.errorbar(x, y, xerr=xs, yerr=ys, fmt="none", ecolor=color,
                        elinewidth=0.8, capsize=2.0, capthick=0.8, zorder=3)

# point-name annotations (offset in points; tuned visually)
# right-segment labels for BERT-ABMIL/ABMIL flow into the outer panel gutter
label_offsets = {
    # placed in left or right segment: (dx, dy), horizontal alignment
    "Snorkel": ((-3, 8), "left"),
    "Rules-only": ((-2, -11), "right"),
    "Sparse BERT": ((5, 6), "left"),
    "BERT-ABMIL": ((10, 9), "left"),
    "Sparse ABMIL (ours)": ((-6, 10), "right"),
    # above-left: the original -11pt offset dropped onto the lower break
    # slashes, same-height placement put the label across its own x error
    # bar, and right-flow placement collides with the ABMIL gutter label
    "AI2TALE": ((-4, 9), "right"),
    "ABMIL": ((8, -10), "left"),
}
for rec in records:
    lab, x, xs, y, ys, marker, color, dagger, ours = rec
    if x <= 0.82:
        ax = axL
    else:
        ax = axR
    (dx, dy), ha = label_offsets[lab]
    txt = lab + ("‡" if dagger else "")
    ax.annotate(txt, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                ha=ha, va="center", fontsize=7,
                fontweight="bold" if ours else "normal",
                color=color if ours else "black",
                arrowprops=dict(arrowstyle="-", lw=0.4, color="0.45",
                                shrinkA=2, shrinkB=4,
                                connectionstyle="arc3,rad=0"),
                clip_on=False, zorder=6)

axL.set_xlim(0.60, 0.82)
axR.set_xlim(0.99, 1.00)
axL.set_ylim(0.40, 0.70)
axL.set_xticks([0.60, 0.70, 0.80])
axR.set_xticks([0.99, 1.00])
# nudge junction labels away from the break so they never merge into "0.80.99"
for lbl in axL.get_xticklabels():
    if lbl.get_text().startswith("0.8"):
        lbl.set_ha("right")
for lbl in axR.get_xticklabels():
    if lbl.get_text().startswith("0.99"):
        lbl.set_ha("left")
axL.set_yticks([0.45, 0.50, 0.55, 0.60, 0.65])
axR.tick_params(labelleft=False)
axL.set_ylabel("GT P@1")
axL.xaxis.set_label_coords(0.5, -0.24)
axL.set_xlabel("Email AUPRC")
for ax in (axL, axR):
    ax.spines["top"].set_visible(False)
axR.spines["left"].set_visible(False)
axL.spines["right"].set_visible(False)
axR.yaxis.tick_right()
axR.tick_params(labelright=False, length=0, axis="y")

# broken-axis slashes (diagonal line segments in axes-fraction coordinates;
# fractions are tuned separately in x/y because the axes are wide and short)
dw, dh = 0.022, 0.05
slk = dict(color="black", lw=0.9, clip_on=False, zorder=10)
for edge_ax, s in ((axL, 1), (axR, -1)):
    x0 = 1 if s == 1 else 0
    edge_ax.plot((x0 - s * dw, x0 + s * dw), (1 - dh, 1 + dh),
                 transform=edge_ax.transAxes, **slk)
    edge_ax.plot((x0 - s * dw, x0 + s * dw), (-dh, dh),
                 transform=edge_ax.transAxes, **slk)

fig.text(0.005, 0.90, "(a)", fontsize=9, fontweight="bold")

# ------------------------------------------------------------- panel (b) --
axb = fig.add_subplot(outer[1])
pairs = [
    ("CNN encoder (production)", cnn_plain, cnn_sparse, cnn_gain, cnn_ci, 1),
    ("Frozen DistilBERT (replication)", bert_plain, bert_sparse,
     bert_gain, bert_ci, 0),
]
for name, p, s, g, ci, y in pairs:
    axb.plot([p, s], [y, y], color="#6b7280", lw=1.6, zorder=2)
    axb.scatter(p, y, s=30, color="#2563eb", zorder=4, edgecolors="white",
                linewidths=0.3)
    axb.scatter(s, y, marker="*", s=95, color="#dc2626", zorder=5,
                edgecolors="none")
    axb.annotate(f"{p:.3f}", xy=(p, y), xytext=(-4, -10),
                 textcoords="offset points", ha="right", va="center",
                 fontsize=7)
    axb.annotate(f"{s:.3f}", xy=(s, y), xytext=(4, -10),
                 textcoords="offset points", ha="left", va="center",
                 fontsize=7)
    wlo, whi = p + ci[0], p + ci[1]
    axb.errorbar((wlo + whi) / 2, y + 0.40, xerr=((whi - wlo) / 2,),
                 fmt="none", ecolor="#444444", elinewidth=0.9,
                 capsize=2.5, capthick=0.9, zorder=3)
    label = (f"+{g:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if g < 0.1
             else f"+{g:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]")
    axb.annotate(label, xy=((wlo + whi) / 2, y + 0.40), xytext=(0, 5),
                 textcoords="offset points", ha="center", va="bottom",
                 fontsize=6.8)

axb.set_ylim(-0.75, 1.55)
axb.set_yticks([1, 0])
axb.set_yticklabels([], fontsize=7)
axb.set_xlim(0.36, 0.72)
axb.set_xticks([0.4, 0.5, 0.6, 0.7])
axb.set_xlabel("P@1 (202 gold-positive emails)")
axb.spines["top"].set_visible(False)
axb.spines["right"].set_visible(False)
# in-axis row labels (left side; the CI whiskers at y+0.40 clear them)
for name, p, s, g, ci, y in pairs:
    axb.annotate(name, xy=(0.365, y + 0.14), ha="left", va="bottom",
                 fontsize=6.8, color="0.15")
axb.annotate("paired per-email 95% CI", xy=(0.365, -0.55), ha="left",
             va="center", fontsize=6.5, style="italic", color="0.25")
fig.text(0.575, 0.90, "(b)", fontsize=9, fontweight="bold")

OUTDIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTDIR / "fig_operating_point.pdf", dpi=300, bbox_inches="tight")
fig.savefig(OUTDIR / "fig_operating_point.png", dpi=200, bbox_inches="tight")
print("Saved fig_operating_point.pdf/.png")
print(f"CNN {cnn_plain:.3f}->{cnn_sparse:.3f} +{cnn_gain:.3f} {cnn_ci}")
print(f"BERT {bert_plain:.3f}->{bert_sparse:.3f} +{bert_gain:.3f} {bert_ci}")
