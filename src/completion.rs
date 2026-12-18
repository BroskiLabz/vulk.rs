//! Buffer only the suffix that could still be part of a stop string.
#[derive(Default)]
pub(crate) struct StopMatcher(String);

impl StopMatcher {
    /// Terminal reconciliation supplies all text since the last visible byte.
    pub fn push(&mut self, stops: &[String], part: String, terminal: bool) -> (String, bool) {
        if stops.is_empty() {
            return (part, false);
        }
        let mut text = if terminal || self.0.is_empty() {
            self.0.clear();
            part
        } else {
            let mut all = std::mem::take(&mut self.0);
            all.push_str(&part);
            all
        };
        // First completed match wins, then the longest ending there.
        if let Some((_, start)) = stops
            .iter()
            .filter_map(|s| text.find(s).map(|i| (i + s.len(), i)))
            .min()
        {
            text.truncate(start);
            return (text, true);
        }
        if !terminal {
            let limit = stops.iter().map(String::len).max().unwrap_or(0);
            let first = text.len().saturating_sub(limit);
            let start = text.ceil_char_boundary(first);
            if let Some((i, _)) = text[start..]
                .char_indices()
                .find(|(i, _)| stops.iter().any(|s| s.starts_with(&text[start + i..])))
            {
                self.0 = text.split_off(start + i);
            }
        }
        (text, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    #[test]
    fn suppressed_or_flushed() {
        let mut m = StopMatcher::default();
        let stops = ["END".into(), "ND".into(), "🌍!".into()];
        assert_eq!(
            m.push(&stops, "test E".into(), false),
            ("test ".into(), false)
        );
        assert_eq!(m.push(&stops, "N".into(), false), ("".into(), false));
        assert_eq!(m.push(&stops, "Dnot sent".into(), false), ("".into(), true));
        assert_eq!(m.push(&stops, "a🌍".into(), false), ("a".into(), false));
        assert_eq!(m.push(&stops, "🌍!".into(), true), ("".into(), true));
        assert_eq!(m.push(&stops, "abcEN".into(), false), ("abc".into(), false));
        assert_eq!(m.push(&stops, "EN".into(), true), ("EN".into(), false));
    }
    proptest! {
        #[test]
        fn boundaries(parts in prop::collection::vec("[aEbND🌍!]{0,12}", 1..30)) {
            let stops = ["END".into(), "🌍!".into(), "ND".into()];
            let all = parts.concat();
            let mut seen = String::new();
            let mut m = StopMatcher::default();
            for part in parts {
                let (s, done) = m.push(&stops, part, false);
                seen.push_str(&s);
                if done { break; }
            }
            seen.push_str(&m.0);
            let end = stops.iter()
                .filter_map(|s| all.find(s).map(|i| (i + s.len(), i)))
                .min().map_or(all.len(), |(_, i)| i);
            prop_assert_eq!(seen, &all[..end]);
        }
    }
}
