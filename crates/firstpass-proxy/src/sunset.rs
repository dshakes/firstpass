//! Model retirement warnings from operator-supplied `[[price]] sunset` dates.
//!
//! `firstpass-core` has no clock, so "how soon" is decided here.

use firstpass_core::config::Config;
use jiff::civil::Date;
use jiff::tz::TimeZone;

/// One configured model with a sunset date.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sunset {
    /// Base `provider/model`.
    pub model: String,
    /// The retirement date.
    pub date: Date,
    /// Days from today; `0` or less means it is today or already past.
    pub days: i64,
}

impl Sunset {
    /// Whether this is inside `horizon_days` (or past), i.e. worth a warning.
    #[must_use]
    pub fn due(&self, horizon_days: u32) -> bool {
        self.days <= i64::from(horizon_days)
    }
}

/// Today in UTC.
#[must_use]
pub fn today() -> Date {
    jiff::Timestamp::now().to_zoned(TimeZone::UTC).date()
}

/// Every configured model with a sunset date, as seen from `today`.
#[must_use]
pub fn sunsets(config: &Config, today: Date) -> Vec<Sunset> {
    config
        .configured_sunsets()
        .into_iter()
        .map(|(model, date)| {
            // Only fails across spans far wider than the calendar `Date` can hold.
            let days = today
                .until(date)
                .map_or(0, |span| i64::from(span.get_days()));
            Sunset { model, date, days }
        })
        .collect()
}

/// Set `firstpass_model_sunset_days{model}`; cardinality is bounded by the configured models.
pub(crate) fn publish(config: &Config, today: Date) {
    for s in sunsets(config, today) {
        metrics::gauge!("firstpass_model_sunset_days", "model" => s.model).set(s.days as f64);
    }
}

/// At startup and after a reload: warn about due models, and blank the gauge of a model that
/// `previous` had and `config` no longer uses, so its alert resolves.
pub(crate) fn announce(previous: Option<&Config>, config: &Config) {
    let today = today();
    if let Some(previous) = previous {
        let now = config.configured_sunsets();
        for model in previous.configured_sunsets().into_keys() {
            if !now.contains_key(&model) {
                metrics::gauge!("firstpass_model_sunset_days", "model" => model).set(f64::NAN);
            }
        }
    }
    for s in sunsets(config, today) {
        if s.due(config.sunset_horizon_days) {
            tracing::warn!(
                model = %s.model,
                sunset = %s.date,
                days_remaining = s.days,
                "configured model is at or near its sunset date"
            );
        }
    }
    publish(config, today);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn due_inside_the_horizon_and_not_outside() {
        let config = Config::parse(
            "[[price]]\nmodel = \"anthropic/m\"\ninput_per_mtok = 1.0\noutput_per_mtok = 1.0\n\
             sunset = \"2027-03-31\"\n[[route]]\nmatch = {}\nmode = \"enforce\"\n\
             ladder = [\"anthropic/m\"]\ngates = [\"non-empty\"]\n",
        )
        .unwrap();
        for (today, days, due) in [
            ("2027-02-28", 31, false),
            ("2027-03-01", 30, true),
            ("2027-03-31", 0, true),
            ("2027-04-02", -2, true),
        ] {
            let got = sunsets(&config, today.parse().unwrap());
            assert_eq!(got.len(), 1);
            assert_eq!(got[0].days, days, "{today}");
            assert_eq!(got[0].due(config.sunset_horizon_days), due, "{today}");
        }
    }
}
