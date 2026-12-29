"""Download hourly PM2.5 (OpenAQ archive) and hourly weather (NOAA ISD). Resumable."""
import concurrent.futures as cf, datetime as dt, pathlib, sys, urllib.error, urllib.request

RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"
AQ = "https://openaq-data-archive.s3.amazonaws.com/records/csv.gz/locationid={l}/year={y}/month={m:02d}/location-{l}-{y}{m:02d}{d:02d}.csv.gz"
WX = "https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{s}.csv"
CITIES = {"Delhi": (8118, "42181099999"), "Mumbai": (8039, "43003099999"),
          "Hyderabad": (8557, "43128099999"), "Chennai": (8558, "43279099999"), "Kolkata": (8172, "42809099999")}
YEARS = range(2016, 2027)

def get(job):
    url, path = job
    if path.exists():
        return "cached"
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=60).read()
            path.write_bytes(data)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
        except OSError:
            pass
    return "failed"

def jobs():
    for city, (loc, wx) in CITIES.items():
        for y in YEARS:
            yield WX.format(y=y, s=wx), RAW / "weather" / f"{city}_{y}.csv"
            d = dt.date(y, 9, 15)
            while d <= dt.date(y, 12, 20):
                yield AQ.format(l=loc, y=y, m=d.month, d=d.day), RAW / "pm25" / city / f"{d}.csv.gz"
                d += dt.timedelta(1)

if __name__ == "__main__":
    from collections import Counter
    with cf.ThreadPoolExecutor(48) as ex:
        c = Counter(ex.map(get, jobs()))
    print(dict(c))
    sys.exit(1 if c["failed"] else 0)
