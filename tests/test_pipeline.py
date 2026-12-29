import pathlib, sys
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from build import clean_pm, nightly, scaled
from model import WX, fake_dates, fit, pct, randomisation

DATES = {y: pd.Timestamp(d) for y, d in {2017: "2017-10-19", 2018: "2018-11-07", 2019: "2019-10-27",
                                         2020: "2020-11-14", 2021: "2021-11-04"}.items()}

def fake_panel(effect, seed=0):
    """Panel with a steep season, weather effects and a known Diwali effect."""
    rng = np.random.default_rng(seed); rows = []
    for y, dt_ in DATES.items():
        for i, c in enumerate(["A", "B", "C"]):
            t = pd.date_range(f"{y}-09-15", f"{y}-12-20"); n = len(t)
            wind, k = rng.gamma(2, 1, n), (t - dt_).days
            ly = 3.5 + i / 3 + rng.normal(0, .3) + .015 * (t.dayofyear - 260) - .4 * np.log1p(wind) + effect * (k == 0) + rng.normal(0, .2, n)
            rows.append(pd.DataFrame({"city": c, "night": t, "year": y, "doy": t.dayofyear, "k": k, "pm": np.exp(ly),
                                      "wind": wind, "temp": rng.normal(25, 3, n), "dpd": rng.normal(8, 2, n), "rain": rng.binomial(1, .1, n)}))
    return pd.concat(rows, ignore_index=True)

@pytest.mark.parametrize("effect", [0.0, 0.7])
def test_recovers_known_effect(effect):
    est = np.mean([fit(fake_panel(effect, s), DATES)[0] for s in range(10)])
    assert est == pytest.approx(effect, abs=.05)

def test_placebo_distribution_ignores_the_real_effect():
    null = randomisation(fake_panel(2.0), DATES, n=100)
    assert abs(null.mean()) < .05 and abs(null).max() < .5

def test_fake_dates_avoid_true_window():
    rng = np.random.default_rng(0)
    for _ in range(200):
        assert all(abs((f - DATES[y]).days) > 3 for y, f in fake_dates(rng, DATES).items())

def test_clean_pm_rejects_wrong_site_and_error_codes():
    r = pd.DataFrame({"datetime": ["2018-11-07T0%d:00:00+05:30" % i for i in range(1, 6)], "parameter": ["pm25"] * 4 + ["o3"],
                      "lat": [28.6358, 28.6358, 28.6358, 54.29, 28.6358], "lon": [77.2245, 77.2245, 77.2245, -109.2, 77.2245],
                      "value": [100, -999, 1985, 50, 60]})
    assert clean_pm(r, "Delhi").pm.tolist() == [100]

def test_night_belongs_to_the_evening_it_started():
    t = pd.date_range("2018-11-07 19:00", "2018-11-08 03:00", freq="h")
    h = pd.DataFrame({"time": t, "pm": 100., "city": "Delhi", "wind": 1., "temp": 20., "dpd": 5., "rain": 0.})
    n = nightly(h).dropna(subset=["pm"])
    assert n.night.tolist() == [pd.Timestamp("2018-11-07")] and n.k.tolist() == [0] and n.n.tolist() == [9]

def test_weather_missing_and_suspect_values():
    out = scaled(pd.Series(["+0250,1", "+9999,9", "+0300,3"]))
    assert out[0] == 25 and out[1:].isna().all()
