"""Clean raw files into one hourly table and one nightly table."""
import concurrent.futures as cf, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
# Expected coordinates. OpenAQ ids are easy to mix up, so every row is checked.
COORDS = {"Delhi": (28.636, 77.224), "Mumbai": (19.073, 72.883), "Hyderabad": (17.384, 78.456),
          "Chennai": (13.088, 80.278), "Kolkata": (22.563, 88.363)}
ERROR_CODES = (1985.0, 2000.0)  # monitor out-of-range codes; appear in long flat runs
DIWALI = {2016: "2016-10-30", 2017: "2017-10-19", 2018: "2018-11-07", 2019: "2019-10-27",
          2020: "2020-11-14", 2021: "2021-11-04", 2022: "2022-10-24", 2023: "2023-11-12",
          2024: "2024-10-31", 2025: "2025-10-20", 2026: "2026-11-08"}
DIWALI = {y: pd.Timestamp(d) for y, d in DIWALI.items()}

def clean_pm(df, city):
    """Keep valid PM2.5 rows from the right place. `time` is the hour ENDING, local."""
    lat, lon = COORDS[city]
    ok = ((df.parameter == "pm25") & (abs(df.lat - lat) < .01) & (abs(df.lon - lon) < .01)
          & df.datetime.str.endswith("+05:30"))
    df = df[ok]
    v = df.value.where((df.value > 0) & ~df.value.isin(ERROR_CODES))
    out = pd.DataFrame({"time": pd.to_datetime(df.datetime.str[:19]), "pm": v}).dropna()
    return out.groupby("time", as_index=False).pm.mean().assign(city=city)

def scaled(col, scale=10.0):
    """ISD packs 'value,quality'; +9999 is missing, quality 2,3,6,7 is suspect."""
    p = col.str.split(",", expand=True)
    x = pd.to_numeric(p[0], errors="coerce")
    return (x / scale).where((abs(x) < 9999) & ~p[1].isin(list("2367")))

def clean_weather(path):
    use = ["DATE", "WND", "TMP", "DEW"]
    w = pd.read_csv(path, usecols=lambda c: c in use + ["AA1", "MW1", "AW1"], low_memory=False, dtype=str)
    p = w.WND.str.split(",", expand=True)
    spd = pd.to_numeric(p[3], errors="coerce")
    spd = (spd / 10).where((spd < 9999) & ~p[4].isin(list("2367")))
    t, d = scaled(w.TMP), scaled(w.DEW)
    rain = pd.Series(0.0, index=w.index)
    for c in ("AA1", "MW1"):
        if c in w:
            if c == "AA1":
                depth = pd.to_numeric(w[c].str.split(",", expand=True)[1], errors="coerce")
                rain = rain.where(~((depth > 0) & (depth < 9999)), 1.0)
            else:  # present-weather codes 50-99 are drizzle, rain, showers, thunderstorm
                code = pd.to_numeric(w[c].str[:2], errors="coerce")
                rain = rain.where(~(code >= 50), 1.0)
    out = pd.DataFrame({"time": pd.to_datetime(w.DATE) + pd.Timedelta("5h30min"),
                        "wind": spd, "temp": t, "dpd": t - d, "rain": rain})
    out["time"] = out.time.dt.ceil("h")
    g = out.groupby("time")
    return g[["wind", "temp", "dpd"]].mean().join(g.rain.max())

def nightly(h):
    """Hours ending 19:00-03:00 belong to the evening they started on."""
    h = h.assign(hr=h.time.dt.hour)
    h["night"] = (h.time - pd.Timedelta("4h")).dt.normalize()
    n = h[(h.hr >= 19) | (h.hr <= 3)].groupby(["city", "night"]).agg(
        pm=("pm", "mean"), n=("pm", "count"), wind=("wind", "mean"), temp=("temp", "mean"),
        dpd=("dpd", "mean"), rain=("rain", "max"))
    n["pm"] = n.pm.where(n.n >= 5)
    a = h[(h.hr >= 12) & (h.hr <= 17)].groupby(["city", "night"]).agg(
        pm_aft=("pm", "mean"), na=("pm", "count"), wind_aft=("wind", "mean"), temp_aft=("temp", "mean"),
        dpd_aft=("dpd", "mean"), rain_aft=("rain", "max"))
    a["pm_aft"] = a.pm_aft.where(a.na >= 4)
    n = n.join(a, how="outer").reset_index()
    n["year"] = n.night.dt.year
    n["doy"] = n.night.dt.dayofyear - n.night.dt.is_leap_year.astype(int)
    n["k"] = (n.night - n.year.map(DIWALI)).dt.days
    return n

def _read(f):
    return pd.read_csv(f)

if __name__ == "__main__":
    parts, audit = [], []
    with cf.ProcessPoolExecutor() as ex:
        for city in COORDS:
            files = sorted((RAW / "pm25" / city).glob("*.csv.gz"))
            raw = pd.concat(ex.map(_read, files, chunksize=50))
            pm = clean_pm(raw, city)
            wx = pd.concat(ex.map(clean_weather, sorted((RAW / "weather").glob(f"{city}_*.csv"))))
            wx = wx[~wx.index.duplicated()]
            parts.append(pm.merge(wx, left_on="time", right_index=True, how="left"))
            audit.append((city, len(raw), len(pm), int(raw.value.isin(ERROR_CODES).sum()), int((raw.value <= 0).sum())))
    h = pd.concat(parts)
    n = nightly(h)
    OUT.mkdir(parents=True, exist_ok=True)
    h.round({c: 3 for c in ["pm", "wind", "temp", "dpd"]}).to_csv(OUT / "hourly.csv.gz", index=False)
    n.round({c: 4 for c in n.select_dtypes("float")}).to_csv(OUT / "nightly.csv", index=False)
    a = pd.DataFrame(audit, columns=["city", "raw_rows", "valid_hours", "error_codes", "zero_or_negative"])
    (ROOT / "results").mkdir(exist_ok=True)
    a.to_csv(ROOT / "results" / "data_audit.csv", index=False)
    print(a.to_string(index=False)); print(n.groupby("city")[["pm", "wind", "temp", "rain"]].count())
    print(n[n.k == 0].pivot(index="year", columns="city", values="n"))
    print(n[n.k == 0].pivot(index="year", columns="city", values="wind"))
