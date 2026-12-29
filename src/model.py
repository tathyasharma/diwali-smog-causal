"""Estimators. Everything takes the nightly table and a {year: date} map."""
import numpy as np, pandas as pd

WX = ["wind", "temp", "dpd", "rain"]
WINDOW = range(-3, 4)

def spline(x, knots):
    """Natural cubic spline basis (Hastie et al., eq. 5.4), without intercept."""
    x = np.asarray(x, float); K = knots[-1]
    d = lambda k: (np.clip(x - k, 0, None) ** 3 - np.clip(x - K, 0, None) ** 3) / (K - k)
    B = np.column_stack([x] + [d(k) - d(knots[-2]) for k in knots[:-2]])
    return (B - B.mean(0)) / B.std(0)

def nuisance(df, wx=WX):
    """City-by-year effects, city-specific season and city-specific weather."""
    cols = [pd.get_dummies(df.city + df.year.astype(str)).to_numpy(float)]
    S = spline(df.doy, [265, 285, 300, 315, 330, 350])
    W = np.empty((len(df), 0))
    if wx:
        W = df[wx].to_numpy(float).copy()
        W[:, 0] = np.log1p(W[:, 0])
        W = (W - W.mean(0)) / W.std(0)
    for c in sorted(df.city.unique()):
        m = (df.city == c).to_numpy(float)[:, None]
        cols += [S * m, W * m]
    return np.hstack(cols)

def prepare(df, y="pm", wx=WX):
    d = df.dropna(subset=[y] + list(wx)).reset_index(drop=True)
    Z = nuisance(d, wx)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    Q = U[:, s > 1e-8 * s[0]]           # orthonormal basis, so residualising is cheap
    resid = lambda A: A - Q @ (Q.T @ A)
    return d, resid, resid(np.log(d[y].to_numpy(float)))

def event_study(d, resid, yres, dates, window=WINDOW):
    """Day-by-day effects in log points (Frisch-Waugh-Lovell)."""
    k = (d.night - d.year.map(dates)).dt.days.to_numpy()
    D = np.column_stack([(k == j).astype(float) for j in window])
    b = np.linalg.lstsq(resid(D), yres, rcond=None)[0]
    return pd.Series(b, index=list(window))

def fit(df, dates, y="pm", wx=WX):
    return event_study(*prepare(df, y, wx), dates)

def fake_dates(rng, true, lo=(10, 10), hi=(11, 25), gap=3):
    out = {}
    for y, t in true.items():
        days = pd.date_range(pd.Timestamp(y, *lo), pd.Timestamp(y, *hi))
        days = days[abs((days - t).days) > gap]
        out[y] = days[rng.integers(len(days))]
    return out

def randomisation(df, true, n=2000, seed=0, y="pm", wx=WX):
    """Null distribution of the day-0 effect. True Diwali windows are left out of the null."""
    k = (df.night - df.year.map(true)).dt.days
    d, resid, yres = prepare(df[abs(k) > 3], y, wx)
    rng = np.random.default_rng(seed)
    return np.array([event_study(d, resid, yres, fake_dates(rng, true))[0] for _ in range(n)])

def year_bootstrap(df, dates, n=1000, seed=1, y="pm", wx=WX):
    """Resample whole years; repeated years get their own fixed effects."""
    years = np.array(sorted(df.year.unique())); rng = np.random.default_rng(seed); out = []
    groups = {y_: g for y_, g in df.groupby("year")}
    for _ in range(n):
        parts, dd = [], {}
        for i, y_ in enumerate(rng.choice(years, len(years))):
            parts.append(groups[y_].assign(year=10000 + i)); dd[10000 + i] = dates[y_]
        out.append(fit(pd.concat(parts), dd, y, wx))
    return pd.DataFrame(out)

pct = lambda b: 100 * (np.exp(b) - 1)
