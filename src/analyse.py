"""Run every estimate and write results/*.csv and results/summary.json."""
import concurrent.futures as cf, itertools, json, pathlib
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from build import DIWALI
from model import *

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
AFT = ["wind_aft", "temp_aft", "dpd_aft", "rain_aft"]
YEARS = range(2017, 2025)
D = {y: DIWALI[y] for y in YEARS}

def load():
    n = pd.read_csv(ROOT / "data/processed/nightly.csv", parse_dates=["night"])
    return n[n.year.isin(YEARS)], n[n.year.isin([2025, 2026])]

def ci(x): return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
def pval(null, b): return (1 + np.sum(abs(null) >= abs(b))) / (1 + len(null))

def event_effects(df, wx=WX, y="pm"):
    """One day-0 effect per city and year; days -3..3 other than 0 are pooled controls."""
    d, resid, yres = prepare(df, y, wx)
    keys = list(d.loc[d.k == 0, ["city", "year"]].itertuples(index=False, name=None))
    ev = [np.flatnonzero((d.k == 0) & (d.city == c) & (d.year == yy)) for c, yy in keys]
    cols = [np.isin(np.arange(len(d)), e).astype(float) for e in ev] + [(d.k == j).to_numpy(float) for j in WINDOW if j]
    b = np.linalg.lstsq(resid(np.column_stack(cols)), yres, rcond=None)[0]
    return pd.DataFrame(keys, columns=["city", "year"]).assign(effect=b[:len(keys)])

def boosted(df):
    """Leave-one-year-out counterfactual. Trained only on nights far from Diwali."""
    d = df.dropna(subset=["pm", "pm_aft"] + WX).copy()
    d["c"] = d.city.astype("category").cat.codes; d["la"] = np.log(d.pm_aft); d["ly"] = np.log(d.pm)
    X = ["c", "doy", "la"] + WX
    d["pred"] = np.nan
    for y in YEARS:
        tr = d[(d.year != y) & (abs(d.k) > 3)]
        g = HistGradientBoostingRegressor(max_iter=250, learning_rate=.05, min_samples_leaf=15,
                                          l2_regularization=1., categorical_features=[0], random_state=0)
        d.loc[d.year == y, "pred"] = g.fit(tr[X], tr.ly).predict(d.loc[d.year == y, X])
    d["gap"] = d.ly - d.pred
    q = d[abs(d.k) > 3]
    r2 = 1 - (q.gap ** 2).sum() / ((q.ly - q.ly.mean()) ** 2).sum()
    e = d[d.k == 0]; rng = np.random.default_rng(2)
    by = {y: g.gap.to_numpy() for y, g in e.groupby("year")}
    yy = list(by); bs = [np.concatenate([by[y] for y in rng.choice(yy, len(yy))]).mean() for _ in range(4000)]
    return dict(effect=e.gap.mean(), ci=ci(bs), r2_normal_nights=r2, events=len(e), normal_night_bias=q.gap.mean())

def hour_table(h, hr):
    t = h[h.time.dt.hour == hr].copy()
    t["night"] = t.time.dt.normalize()
    t["year"] = t.night.dt.year
    t["doy"] = t.night.dt.dayofyear - t.night.dt.is_leap_year.astype(int)
    return t

def _hour_job(a):
    """Effects at one clock hour on days -1..3, with a placebo band and year bootstrap."""
    h, hr = a
    t = hour_table(h, hr)
    win = range(-3, 5)
    b = event_study(*prepare(t), D, win)
    k = (t.night - t.year.map(D)).dt.days
    P = prepare(t[abs(k) > 4]); rng = np.random.default_rng(100)   # same fake dates at every hour
    null = np.array([event_study(*P, fake_dates(rng, D), win).to_numpy() for _ in range(300)])
    rng = np.random.default_rng(200); g = {y: x for y, x in t.groupby("year")}; bs = []
    for _ in range(200):                                          # same year draws at every hour
        parts, dd = [], {}
        for i, y in enumerate(rng.choice(list(YEARS), len(YEARS))):
            parts.append(g[y].assign(year=10000 + i)); dd[10000 + i] = D[y]
        bs.append(event_study(*prepare(pd.concat(parts)), dd, win).to_numpy())
    return hr, b, null, np.array(bs)

def hourly_and_share(ex):
    h = pd.read_csv(ROOT / "data/processed/hourly.csv.gz", parse_dates=["time"])
    h = h[h.time.dt.year.isin(YEARS)]
    out = list(ex.map(_hour_job, [(h, i) for i in range(24)]))
    rows, boot = [], {}
    for hr, b, null, bs in out:
        for j, k in enumerate(b.index):
            off = 24 * k + hr
            if -12 <= off <= 72:
                lo, hi = np.percentile(null[:, j], [2.5, 97.5])
                rows.append((off, b[k], lo, hi, *np.percentile(bs[:, j], [2.5, 97.5]))); boot[off] = bs[:, j]
    prof = pd.DataFrame(rows, columns=["hours_from_midnight_of_diwali", "effect", "null_lo", "null_hi", "ci_lo", "ci_hi"]).sort_values("hours_from_midnight_of_diwali")
    beta = prof.set_index("hours_from_midnight_of_diwali").effect
    # Exposure: attributable fraction 1-exp(-b) of what was actually measured in hours ending 19..54
    h = h.assign(year=h.time.dt.year); h["off"] = (h.time - h.year.map(D)).dt.total_seconds() / 3600
    season = h[(h.time >= pd.to_datetime(h.year.astype(str) + "-10-15")) & (h.time < pd.to_datetime(h.year.astype(str) + "-12-01"))]
    rec, reps, wide = [], [], []
    for (c, y), g in season.groupby(["city", "year"]):
        w = g[(g.off >= 19) & (g.off <= 54)]
        if len(w) < 24 or len(g) < .6 * 47 * 24: continue
        o = w.off.astype(int)
        excess = (w.pm * (1 - np.exp(-o.map(beta)))).mean() * 36
        total = g.pm.mean() * 47 * 24
        B = np.column_stack([boot[i] for i in o])
        reps.append((w.pm.to_numpy() * (1 - np.exp(-B))).mean(1) * 36 / total)
        rec.append((c, y, g.pm.mean(), excess, excess / total))
        # Generous version: from the evening before Diwali to three days after, ignoring negative effects
        v = g[(g.off >= -5) & (g.off <= 72)]
        wide.append((v.pm * (1 - np.exp(-v.off.astype(int).map(beta).clip(lower=0)))).mean() * 78 / total)
    s = pd.DataFrame(rec, columns=["city", "year", "season_mean_pm", "excess_ug_h", "share"])
    R = np.array(reps)
    return prof, s, dict(mean_share=s.share.mean(), ci=ci(R.mean(0)), city_years=len(s), generous_share=float(np.mean(wide)),
                         by_city=s.groupby("city").share.mean().round(4).to_dict(), max_share=s.share.max())

def ban(e):
    """Delhi effect minus mean effect elsewhere, year by year; 2020-24 ban years vs 2017-19."""
    w = e.pivot(index="year", columns="city", values="effect")
    w = w[["Delhi", "Mumbai", "Hyderabad", "Chennai"]]
    gap = (w.Delhi - w.drop(columns="Delhi").mean(axis=1)).dropna()
    a, b = gap[gap.index < 2020], gap[gap.index >= 2020]
    t = stats.ttest_ind(b, a, equal_var=False); c = t.confidence_interval()
    diff = b.mean() - a.mean(); v = gap.to_numpy()
    perm = [v[list(i)].mean() - np.delete(v, list(i)).mean() for i in itertools.combinations(range(len(v)), len(b))]
    se = t.statistic and diff / t.statistic
    return dict(diff_log=diff, ci=[c.low, c.high], p_perm=float(np.mean(np.abs(perm) >= abs(diff) - 1e-12)),
                years_before=len(a), years_after=len(b), detectable_log_80pct=float((stats.t.ppf(.975, t.df) + stats.t.ppf(.8, t.df)) * se))

def main():
    m, late = load(); S = {}
    ex = cf.ProcessPoolExecutor()
    ri = [ex.submit(randomisation, m, D, 500, s) for s in range(4)]
    bs = [ex.submit(year_bootstrap, m, D, 500, s) for s in range(10, 14)]
    ria = ex.submit(randomisation, m, D, 1000, 7, "pm_aft", AFT)
    rin = ex.submit(randomisation, m, D, 1000, 8, "pm", [])
    b = fit(m, D); null = np.concatenate([f.result() for f in ri]); B = pd.concat([f.result() for f in bs])
    pd.DataFrame({"day": b.index, "effect": b.values, "lo": B.quantile(.025).values, "hi": B.quantile(.975).values}).to_csv(RES / "event_study.csv", index=False)
    pd.Series(null, name="placebo_effect").to_csv(RES / "placebo.csv", index=False)
    d = prepare(m)[0]; e0 = d[d.k == 0]
    S["main"] = dict(effect_log=b[0], effect_pct=pct(b[0]), ci_pct=[pct(x) for x in ci(B[0])], p_randomisation=pval(null, b[0]),
                     placebo_sd=null.std(), largest_placebo_pct=pct(abs(null).max()), nights=len(d), diwali_city_nights=len(e0),
                     diwalis=int(e0.year.nunique()), median_diwali_pm=e0.pm.median(),
                     by_day_pct={int(k): pct(v) for k, v in b.items()})
    ba = fit(m, D, "pm_aft", AFT); na = ria.result()
    S["afternoon_control"] = dict(effect_pct=pct(ba[0]), p=pval(na, ba[0]))
    raw = [(f"Drop {c}", fit(m[m.city != c], D)[0]) for c in sorted(m.city.unique())]
    raw += [(f"Drop {y}", fit(m[m.year != y], D)[0]) for y in YEARS]
    raw += [(f"Only {c}", fit(m[m.city == c], D)[0]) for c in sorted(m.city.unique())]
    nw = fit(m, D, wx=[]); raw.append(("No weather", nw[0])); nn = rin.result()
    pd.DataFrame(raw, columns=["spec", "effect"]).assign(pct=lambda x: pct(x.effect)).to_csv(RES / "robustness.csv", index=False)
    S["leave_one_out_pct"] = [min(pct(v) for s, v in raw if s.startswith("Drop")), max(pct(v) for s, v in raw if s.startswith("Drop"))]
    S["no_weather"] = dict(effect_pct=pct(nw[0]), p=pval(nn, nw[0]))
    e = event_effects(m); e.to_csv(RES / "event_effects.csv", index=False)
    S["events_positive"] = [int((e.effect > 0).sum()), len(e)]
    S["boosted"] = boosted(m); S["boosted"]["effect_pct"] = pct(S["boosted"]["effect"]); S["boosted"]["ci_pct"] = [pct(x) for x in S["boosted"]["ci"]]
    el = event_effects(late, wx=[]); el.to_csv(RES / "replication_2025_26.csv", index=False)
    S["replication"] = dict(effect_pct=pct(el.effect.mean()), events=len(el), each={f"{r.city} {r.year}": pct(r.effect) for r in el.itertuples()})
    S["ban"] = ban(e)
    prof, share, S["share"] = hourly_and_share(ex)
    prof.to_csv(RES / "hourly_profile.csv", index=False); share.to_csv(RES / "exposure_share.csv", index=False)
    i = prof.effect.idxmax(); S["peak"] = dict(hour_offset=int(prof.hours_from_midnight_of_diwali[i]), pct=pct(prof.effect[i]))
    (RES / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps(S, indent=1, default=lambda x: round(float(x), 4)))
    print(pd.read_csv(RES / "robustness.csv").round(2).to_string()); print(e.pivot(index="year", columns="city", values="effect").round(2))
    print(prof.round(2).to_string())

if __name__ == "__main__":
    main()
