//! `robots.txt` (`Allow` / `Disallow` / `Crawl-delay`) and `noindex` compliance checks.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RobotsPolicy {
    pub crawl_delay_secs: Option<f64>,
    pub allow_rules: Vec<String>,
    pub disallow_rules: Vec<String>,
}

#[derive(Default)]
struct RobotsGroup {
    agents: Vec<String>,
    allow_rules: Vec<String>,
    disallow_rules: Vec<String>,
    crawl_delay_secs: Option<f64>,
}

impl RobotsPolicy {
    /// Parse `robots.txt` preferring `user_agent` (`MeridianBot`) over wildcard `*`.
    pub fn parse(robots_txt: &str, user_agent: &str) -> Self {
        let target_ua = user_agent.to_ascii_lowercase();
        let mut groups: Vec<RobotsGroup> = Vec::new();
        let mut cur = RobotsGroup::default();
        let mut seen_non_ua_directive = false;

        for raw_line in robots_txt.lines() {
            let line = match raw_line.split('#').next() {
                Some(prefix) => prefix.trim(),
                None => continue,
            };
            if line.is_empty() {
                if !cur.agents.is_empty() {
                    groups.push(std::mem::take(&mut cur));
                }
                seen_non_ua_directive = false;
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once(':') else {
                continue;
            };
            let key = raw_key.trim().to_ascii_lowercase();
            let val = raw_val.trim();

            if key == "user-agent" {
                if seen_non_ua_directive && !cur.agents.is_empty() {
                    groups.push(std::mem::take(&mut cur));
                }
                seen_non_ua_directive = false;
                cur.agents.push(val.to_ascii_lowercase());
            } else {
                seen_non_ua_directive = true;
                match key.as_str() {
                    "allow" if !val.is_empty() => cur.allow_rules.push(val.to_string()),
                    "disallow" if !val.is_empty() => cur.disallow_rules.push(val.to_string()),
                    "crawl-delay" => {
                        if let Ok(delay) = val.parse::<f64>() {
                            if delay.is_finite() && delay >= 0.0 {
                                cur.crawl_delay_secs = Some(delay);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !cur.agents.is_empty() {
            groups.push(cur);
        }

        let exact_groups: Vec<&RobotsGroup> = groups
            .iter()
            .filter(|g| {
                g.agents
                    .iter()
                    .any(|a| a != "*" && (target_ua.starts_with(a.as_str()) || a == &target_ua))
            })
            .collect();

        let chosen: Vec<&RobotsGroup> = if !exact_groups.is_empty() {
            exact_groups
        } else {
            groups
                .iter()
                .filter(|g| g.agents.iter().any(|a| a == "*"))
                .collect()
        };

        let mut policy = Self::default();
        for grp in chosen {
            policy.allow_rules.extend(grp.allow_rules.iter().cloned());
            policy.disallow_rules.extend(grp.disallow_rules.iter().cloned());
            if let Some(d) = grp.crawl_delay_secs {
                policy.crawl_delay_secs = Some(match policy.crawl_delay_secs {
                    Some(prev) => prev.max(d),
                    None => d,
                });
            }
        }
        policy
    }

    /// Return `true` iff `path` is permitted under longest-prefix matching (`Allow` wins ties).
    pub fn is_allowed(&self, path: &str) -> bool {
        let mut best_allow = 0usize;
        for rule in &self.allow_rules {
            if rule_matches(path, rule) {
                best_allow = best_allow.max(rule.len());
            }
        }
        let mut best_disallow = 0usize;
        for rule in &self.disallow_rules {
            if rule_matches(path, rule) {
                best_disallow = best_disallow.max(rule.len());
            }
        }
        if best_disallow == 0 {
            return true;
        }
        best_allow >= best_disallow
    }
}

fn rule_matches(path: &str, rule: &str) -> bool {
    if let Some(stripped) = rule.strip_suffix('$') {
        path == stripped
    } else if !rule.contains('*') {
        path.starts_with(rule)
    } else {
        let prefix = rule.split('*').next().unwrap_or("");
        path.starts_with(prefix)
    }
}

/// Detect `<meta name="robots"|"meridianbot" content="...noindex...">` regardless of attr order.
pub fn has_html_noindex(html: &str) -> bool {
    let lower = html.to_ascii_lowercase();
    let mut search_from = 0usize;
    while let Some(rel_start) = lower[search_from..].find("<meta") {
        let abs_start = search_from + rel_start;
        let Some(rel_end) = lower[abs_start..].find('>') else {
            break;
        };
        let tag = &lower[abs_start..abs_start + rel_end + 1];
        let is_robots_name = tag.contains("name=\"robots\"")
            || tag.contains("name='robots'")
            || tag.contains("name=\"meridianbot\"")
            || tag.contains("name='meridianbot'");
        if is_robots_name && contains_noindex_directive(tag) {
            return true;
        }
        search_from = abs_start + rel_end + 1;
    }
    false
}

pub fn header_has_noindex(x_robots_tag: &str) -> bool {
    contains_noindex_directive(&x_robots_tag.to_ascii_lowercase())
}

fn contains_noindex_directive(s: &str) -> bool {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .any(|tok| tok == "noindex" || tok == "none")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn robots_parser_respects_bot_override_longest_prefix_and_crawl_delay() {
        let txt = "\
User-agent: *
Disallow: /private/
Allow: /private/public-paper.html
Crawl-delay: 2

User-agent: MeridianBot
Disallow: /tmp/
Allow: /tmp/allowed/
Crawl-delay: 3.5 # polite rate
";
        let bot_pol = RobotsPolicy::parse(txt, "MeridianBot");
        assert_eq!(bot_pol.crawl_delay_secs, Some(3.5));
        assert!(bot_pol.is_allowed("/private/secret"));
        assert!(!bot_pol.is_allowed("/tmp/dump"));
        assert!(bot_pol.is_allowed("/tmp/allowed/index.html"));

        let wild_pol = RobotsPolicy::parse(txt, "OtherBot");
        assert_eq!(wild_pol.crawl_delay_secs, Some(2.0));
        assert!(!wild_pol.is_allowed("/private/secret"));
        assert!(wild_pol.is_allowed("/private/public-paper.html"));
    }

    #[test]
    fn html_and_header_noindex_detected_accurately() {
        assert!(has_html_noindex(
            r#"<html><head><meta content="nofollow, noindex" name="robots"></head></html>"#
        ));
        assert!(has_html_noindex(
            r#"<meta name='MeridianBot' content='noindex'>"#
        ));
        assert!(!has_html_noindex(
            r#"<html><head><meta name="robots" content="index, follow"></head></html>"#
        ));
        assert!(header_has_noindex("meridianbot: noindex, noarchive"));
        assert!(!header_has_noindex("all"));
    }
}
