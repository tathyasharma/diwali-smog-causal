# Does Diwali cause India's winter smog?

A causal analysis of hourly PM2.5 in five Indian cities, 2017 to 2024.

**Short answer.** Diwali night nearly triples PM2.5 (+171%, 95% interval +131% to +232%). But the spike is short, so it explains only about 1.8% of the PM2.5 that these cities breathe between 15 October and 30 November. Diwali causes the worst nights, not the smog season.

![Hourly effect of Diwali on PM2.5](figures/1_hourly_profile.png)

## Why this is hard, and the idea that solves it

Diwali falls just as crop burning, cooler nights and still air push pollution up anyway. A before-and-after comparison mixes all of that together.

Diwali follows the lunar calendar, so its date moved between 19 October and 14 November in these years. Crop burning and the weather follow the solar calendar. That gives a natural experiment: the same week of the year is sometimes Diwali and sometimes not.

## Data

| Source | What | Link |
|---|---|---|
| OpenAQ archive | Hourly PM2.5 from US diplomatic-post monitors in Delhi, Mumbai, Hyderabad, Chennai and Kolkata | [openaq-data-archive](https://registry.opendata.aws/openaq/) |
| NOAA Integrated Surface Database | Airport wind, temperature, humidity and rain | [noaa-isd](https://registry.opendata.aws/noaa-isd/) |

The main model uses 2,881 city-nights, including 30 Diwali nights across 8 years. After cleaning there are 83,709 valid hourly PM2.5 readings from 2016 to 2026.

Problems found in the raw data and fixed in `src/build.py`:
- Station ids can point to the wrong place. One id tried for Chennai is an ozone monitor in Canada, so every row is checked against the city's coordinates.
- `-999` means missing, and flat runs of `1985` or `2000` are monitor error codes. Two such codes fall on the evening of 18 October 2017 in Chennai and may be real overload from fireworks. Dropping them can only make the estimate smaller.

## Method

- **Outcome:** log of mean PM2.5 from 18:00 to 03:00.
- **Model:** event-study regression with city-by-year effects, a separate smooth season for each city, and a separate weather response for each city.
- **Uncertainty:** all cities share one Diwali a year, so there are 8 independent events and not 2,881. I use two methods that respect this: 2,000 sets of fake Diwali dates, and a bootstrap that resamples whole years.

The [analysis plan](ANALYSIS_PLAN.md) was written before any effect was estimated.

## Results

| Check | Effect on Diwali night | Evidence |
|---|---|---|
| **Main model** | **+171%** | 95% interval +131% to +232%, randomisation p < 0.001 |
| Gradient boosting, always predicting an unseen year | +191% | 95% interval +162% to +230%; R² 0.88 on normal nights |
| No weather controls | +160% | p = 0.001 |
| Leave out any one city or year | +141% to +203% | 13 re-runs |
| 2025 and 2026 Diwalis, kept out of the main model | +296% | 3 city-nights only, each positive |
| Diwali afternoon, before most fireworks (should be near zero) | -15% | p = 0.16, no detectable effect |

![Placebo test](figures/2_placebo_test.png)

Fake Diwali dates gave effects between -30% and +32%.

**Share of the season.** Diwali accounts for 1.8% of PM2.5 exposure from 15 October to 30 November (95% interval 1.0% to 2.4%). Counting the evening before through three days after, and ignoring all negative hours, raises this to 2.3%.

![Effects by city](figures/3_by_city.png)

**Did Delhi's firecracker bans work?** This data cannot say. Relative to the other cities, Delhi's effect in 2020-2024 changed by +49%, with an interval from -30% to +219%. With three years before and four after, only a change of roughly 2.8 times would have been reliably detected. A "no significant effect" headline would be wrong here.

## Limits

- One monitor per city, so this describes those neighbourhoods and not whole cities.
- The estimate is for everything about Diwali night, including traffic and cooking. The night-time timing points to fireworks but does not prove it.
- Mixing height, which controls how much pollution is trapped near the ground, is not measured. The fake-date test covers the usual variation in it.
- The exposure share is outdoor concentration over time. It says nothing about health effects, and short extreme spikes may matter in their own way.
- Tamil Nadu often celebrates a day earlier, so the Chennai estimate on the common date may be too low.

## Changes from the plan

- 2016 is dropped because the archive starts on 9 November that year, after Diwali.
- The wider 2.3% exposure figure was added afterwards as a stress test.

## Related work

[Ghei and Sane (2018)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6089419/) studied Delhi over four Diwalis from 2013 to 2016. This project covers five cities and eight later Diwalis, adds inference based on fake dates, and measures the share of the season.

## Run it

```
pip install -r requirements.txt
make all     # a few minutes, needs internet for the first step
make test    # 7 tests, including recovery of a known planted effect
```
