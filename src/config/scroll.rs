//! YAML scroll configuration for `bfb scroll --file` / `--example`.
//!
//! Describes only the *shape* of scroll requests (which collection, which
//! payload filters). The *how* (number of requests, limit, parallelism, uri, …)
//! stays on the CLI.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use qdrant_client::qdrant::{Direction, OrderBy};

use crate::config::search::{FilterPayloadConfig, SearchCollectionConfig};

/// How a request traverses the collection. Orthogonal to `requests:` — any mode
/// can be combined with any filter template.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScrollMode {
    /// Fetch the first page matching the filter; every request starts at the top.
    #[default]
    Scroll,
    /// Walk the collection: each request resumes from the previous page's cursor,
    /// wrapping to the start once exhausted.
    Sequential,
    /// Random sample: a `query` with `sample: random` and no vector.
    Sample,
}

/// Top-level document: `{ collection: { name }, mode, order_by, requests: [ … ] }`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScrollConfig {
    pub collection: SearchCollectionConfig,
    #[serde(default)]
    pub mode: ScrollMode,
    /// `mode: scroll` only: order each page by a payload field instead of by id.
    #[serde(default)]
    pub order_by: Option<OrderByConfig>,
    pub requests: Vec<ScrollRequestConfig>,
}

/// A scroll page ordered by a payload field's values (`order_by`). The server
/// needs an index on the field that orders: an integer one with its range
/// index, a float or a datetime one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrderByConfig {
    pub key: String,
    #[serde(default)]
    pub direction: OrderDirection,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrderDirection {
    #[default]
    Asc,
    Desc,
}

impl From<&OrderByConfig> for OrderBy {
    fn from(config: &OrderByConfig) -> Self {
        OrderBy {
            key: config.key.clone(),
            direction: Some(match config.direction {
                OrderDirection::Asc => Direction::Asc,
                OrderDirection::Desc => Direction::Desc,
            } as i32),
            start_from: None,
        }
    }
}

/// One scroll-request template. At benchmark time one is picked at random per
/// request, with fresh random filter values.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScrollRequestConfig {
    /// Payload conditions, ANDed together. Empty scrolls the whole collection.
    #[serde(default)]
    pub filters: Vec<FilterPayloadConfig>,
}

pub fn parse(text: &str, origin: &str) -> Result<ScrollConfig> {
    let config: ScrollConfig = serde_yaml::from_str(text)
        .with_context(|| format!("failed to parse scroll config {origin}"))?;
    config.validate()?;
    Ok(config)
}

impl ScrollConfig {
    pub fn validate(&self) -> Result<()> {
        if self.requests.is_empty() {
            bail!("scroll config must declare at least one entry under `requests`");
        }
        if let Some(order_by) = &self.order_by {
            if order_by.key.is_empty() {
                bail!("`order_by.key` must name a payload field");
            }
            // A sequential walk pages by offset, which Qdrant refuses with an
            // order, and a sample has no order.
            if self.mode != ScrollMode::Scroll {
                bail!("`order_by` applies to `mode: scroll` only");
            }
        }
        for (index, request) in self.requests.iter().enumerate() {
            for filter in &request.filters {
                filter.validate(&format!("requests[{index}]"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scroll_config_example() {
        let config = crate::config::examples::lookup("scroll-config")
            .map(|e| super::parse(e.yaml, e.name).unwrap())
            .unwrap();
        assert!(!config.requests.is_empty());
    }

    #[test]
    fn parses_filtered_and_unfiltered_templates() {
        let config: ScrollConfig = serde_yaml::from_str(
            "collection:\n  name: x\nrequests:\n  - filters: []\n  - filters:\n      - name: color\n        type: keyword\n        source: { type: random, cardinality: 100 }\n",
        )
        .unwrap();
        config.validate().unwrap();

        assert_eq!(config.collection.name, "x");
        assert_eq!(config.mode, ScrollMode::Scroll);
        assert!(config.requests[0].filters.is_empty());
        assert_eq!(config.requests[1].filters[0].name, "color");
    }

    #[test]
    fn rejects_a_config_with_no_requests() {
        let config: ScrollConfig =
            serde_yaml::from_str("collection:\n  name: x\nrequests: []\n").unwrap();
        assert!(config.validate().is_err());
    }

    #[test]
    fn parses_an_order_and_builds_its_request() {
        let config: ScrollConfig = serde_yaml::from_str(
            "collection:\n  name: x\norder_by: { key: price, direction: desc }\nrequests:\n  - filters: []\n",
        )
        .unwrap();
        config.validate().unwrap();
        let order_by = config.order_by.as_ref().unwrap();
        assert_eq!(order_by.direction, OrderDirection::Desc);
        let request = OrderBy::from(order_by);
        assert_eq!(request.key, "price");
        assert_eq!(request.direction, Some(Direction::Desc as i32));
        assert_eq!(request.start_from, None);

        let ascending: OrderByConfig = serde_yaml::from_str("key: price\n").unwrap();
        assert_eq!(ascending.direction, OrderDirection::Asc);
    }

    #[test]
    fn rejects_an_order_outside_scroll_mode_or_without_a_key() {
        for (mode, key) in [("sequential", "price"), ("sample", "price"), ("scroll", "")] {
            let config: ScrollConfig = serde_yaml::from_str(&format!(
                "collection:\n  name: x\nmode: {mode}\norder_by: {{ key: \"{key}\" }}\nrequests:\n  - filters: []\n"
            ))
            .unwrap();
            assert!(config.validate().is_err(), "{mode} {key:?}");
        }
    }

    #[test]
    fn parses_every_mode() {
        for (text, expected) in [
            ("sequential", ScrollMode::Sequential),
            ("sample", ScrollMode::Sample),
            ("scroll", ScrollMode::Scroll),
        ] {
            let config: ScrollConfig = serde_yaml::from_str(&format!(
                "collection:\n  name: x\nmode: {text}\nrequests:\n  - filters: []\n"
            ))
            .unwrap();
            assert_eq!(config.mode, expected);
        }
    }
}
