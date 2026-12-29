# Analysis plan

Written after checking which files exist and how clean they are, and before estimating any Diwali effect.

**Question.** By how much does Diwali night raise PM2.5 in Indian cities, and what share of the October-November smog does that explain?

**Identification.** Diwali follows the lunar calendar, so its date moves between 19 October and 14 November. Crop-residue burning, cooling and calmer winds follow the solar calendar. Comparing the same time of year with and without Diwali separates the two.

**Sample.** US diplomatic-post monitors in Delhi, Mumbai, Hyderabad, Chennai and Kolkata, 15 September to 20 December, 2016-2024 (years with weather data). 2025-2026 have no usable weather file and are held back as a replication sample.

**Outcome.** Log of mean PM2.5 over the hours ending 19:00 to 03:00 local time. At least 5 of the 9 hours must be valid.

**Primary model.** OLS with dummies for days -3 to +3 around Diwali, city-by-year fixed effects, city-specific seasonal splines, and city-specific weather slopes (log wind speed, temperature, dew-point depression, rain). Target: the day-0 coefficient.

**Inference.** All cities share one Diwali date a year, so there are only as many independent events as years.
1. Randomisation inference: draw a fake Diwali for each year from 10 October to 25 November, more than 3 days from the true one, refit, and repeat 2,000 times.
2. Confidence interval from resampling whole years.

**Checks fixed in advance.**
- Negative-control outcome: the same model on Diwali afternoon (12:00-17:00), before most fireworks. It should be near zero.
- Leave one city out and leave one year out.
- A gradient-boosted counterfactual, always predicting a year it was not trained on.
- No-weather version, then the same version on 2025-2026.

**Secondary questions.**
- Share of 15 October to 30 November PM2.5 exposure due to Diwali (excess over the 36 hours from 18:00).
- Did Delhi's 2020-2024 firecracker bans shrink its effect relative to the other cities? Expected to be underpowered, so the interval is reported and not only the p-value.
