"""Draw the three figures from results/."""
import json, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from model import pct
ROOT = pathlib.Path(__file__).resolve().parents[1]; R, F = ROOT / "results", ROOT / "figures"
F.mkdir(exist_ok=True)
S = json.loads((R / "summary.json").read_text())
BLUE, INK, MUTED, GRID, BAND, BG = "#257de0", "#191919", "#666666", "#e4e4e4", "#dcdcdc", "#ffffff"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlepad": 12})

def save(fig, name):
    fig.tight_layout(); fig.savefig(F / name, dpi=180); plt.close(fig)

p = pd.read_csv(R / "hourly_profile.csv"); x = p.hours_from_midnight_of_diwali
fig, ax = plt.subplots(figsize=(8.2, 4.2))
ax.fill_between(x, pct(p.null_lo), pct(p.null_hi), color=BAND, lw=0)
ax.fill_between(x, pct(p.ci_lo), pct(p.ci_hi), color=BLUE, alpha=.16, lw=0)
ax.plot(x, pct(p.effect), color=BLUE, lw=2); ax.axhline(0, color=MUTED, lw=.8)
ax.set_xticks([-12, 0, 12, 24, 36, 48, 60, 72], ["noon\nday before", "midnight", "noon\nDiwali", "midnight", "noon\nday +1", "midnight", "noon\nday +2", "midnight"])
ax.set_xlim(-12, 72); ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True); ax.yaxis.set_major_formatter("{x:+.0f}%")
i = pct(p.effect).idxmax(); ax.plot(x[i], pct(p.effect[i]), "o", ms=8, color=BLUE, mec=BG, mew=2)
ax.annotate(f"Peak {pct(p.effect[i]):+.0f}% in the hour before midnight", (x[i], pct(p.effect[i])), xytext=(28, 290), color=INK)
ax.text(57, 48, "95% range of fake Diwalis", color=MUTED, fontsize=9)
ax.set_title("PM2.5 jumps after dark on Diwali and fades by the next morning"); ax.set_ylabel("Change in PM2.5 against a normal day")
save(fig, "1_hourly_profile.png")

z = pct(pd.read_csv(R / "placebo.csv").placebo_effect); a = S["main"]["effect_pct"]
fig, ax = plt.subplots(figsize=(8.2, 3.4))
ax.hist(z, bins=40, color="#a9a8a2", edgecolor=BG, lw=.8); ax.axvline(a, color=BLUE, lw=2.5)
ax.text(a - 3, ax.get_ylim()[1] * .8, f"Real Diwali\n{a:+.0f}%", ha="right"); ax.text(max(z) + 6, ax.get_ylim()[1] * .3, "2,000 fake Diwalis", color=MUTED)
ax.xaxis.set_major_formatter("{x:+.0f}%"); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_title("No random set of dates comes close to the real one"); ax.set_xlabel("Estimated night-time effect on PM2.5"); save(fig, "2_placebo_test.png")

e = pd.read_csv(R / "event_effects.csv"); order = e.groupby("city").effect.mean().sort_values().index
fig, ax = plt.subplots(figsize=(8.2, 3.6))
for i, c in enumerate(order):
    g = e[e.city == c]; ax.plot(pct(g.effect), [i] * len(g), "o", ms=9, color=BLUE, alpha=.55, mec=BG, mew=1)
    ax.plot([pct(g.effect.mean())] * 2, [i - .28, i + .28], color=INK, lw=2.5)
ax.axvline(0, color=MUTED, lw=.8); ax.set_yticks(range(len(order)), order); ax.set_xscale("function", functions=(lambda v: np.log1p(np.clip(v, -99, None) / 100), lambda v: 100 * np.expm1(v)))
ax.set_xticks([0, 50, 100, 200, 400, 800]); ax.xaxis.set_major_formatter("{x:+.0f}%"); ax.set_xlim(-15, 900); ax.grid(axis="x", color=GRID, lw=.7); ax.set_axisbelow(True)
ax.set_title(f"The effect is positive on {S['events_positive'][0]} of {S['events_positive'][1]} city-Diwalis, but its size varies a lot")
ax.set_xlabel("Night-time effect on PM2.5 (dot = one Diwali, bar = city average, log scale)"); save(fig, "3_by_city.png")
