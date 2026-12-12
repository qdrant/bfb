//! Re-ranking a dense request's nearest neighbours: maximal marginal relevance
//! (`mmr`) or a score formula (`formula`), both from Qdrant's Query API.

use std::collections::HashMap;

use anyhow::{Result, bail};
use qdrant_client::qdrant::{
    Condition, DecayParamsExpression, Expression, Formula, FormulaBuilder, Mmr, MmrBuilder,
    r#match::MatchValue,
};
use serde::{Deserialize, Serialize};

/// `mmr: { diversity, candidates_limit }`: the request's vector searched with
/// maximal marginal relevance. Both are optional, with the server's defaults.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MmrConfig {
    /// 0 ranks by relevance alone, 1 by dissimilarity to what is already picked.
    #[serde(default)]
    pub diversity: Option<f32>,
    /// Nearest neighbours MMR picks from. Server default: the request's limit.
    #[serde(default)]
    pub candidates_limit: Option<u32>,
}

impl MmrConfig {
    pub fn validate(&self, at: &str) -> Result<()> {
        if let Some(d) = self.diversity
            && !(0.0..=1.0).contains(&d)
        {
            bail!("{at}: `mmr.diversity` must be in [0, 1]; got {d}");
        }
        if self.candidates_limit == Some(0) {
            bail!("{at}: `mmr.candidates_limit` must be > 0");
        }
        Ok(())
    }

    pub fn to_mmr(&self) -> Mmr {
        let mut b = MmrBuilder::new();
        if let Some(d) = self.diversity {
            b = b.diversity(d);
        }
        if let Some(c) = self.candidates_limit {
            b = b.candidates_limit(c);
        }
        b.build()
    }
}

/// `formula: { expression, defaults, candidates }`: the `candidates` nearest
/// neighbours of the request's vector, rescored by `expression`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FormulaConfig {
    pub expression: FormulaExpr,
    /// Values for payload variables a point lacks.
    #[serde(default)]
    pub defaults: HashMap<String, serde_json::Value>,
    /// How many nearest neighbours the formula rescores (the prefetch's limit).
    pub candidates: u64,
}

impl FormulaConfig {
    pub fn validate(&self, at: &str) -> Result<()> {
        if self.candidates == 0 {
            bail!("{at}: `formula.candidates` must be > 0");
        }
        self.expression
            .validate(&format!("{at}.formula.expression"))
    }

    pub fn to_formula(&self) -> Formula {
        let mut b = FormulaBuilder::new(self.expression.to_expression());
        for (key, value) in &self.defaults {
            b = b.add_default(key.clone(), value.clone());
        }
        b.build()
    }
}

/// One node of a formula: a number is a constant, a string a variable (`$score`,
/// `$score[1]` or a payload key), and a single-key mapping an operation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum FormulaExpr {
    Constant(f32),
    Variable(String),
    Op(Box<FormulaOp>),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum FormulaOp {
    Sum(Vec<FormulaExpr>),
    Mult(Vec<FormulaExpr>),
    Max(Vec<FormulaExpr>),
    Min(Vec<FormulaExpr>),
    Neg(FormulaExpr),
    Abs(FormulaExpr),
    Sqrt(FormulaExpr),
    Exp(FormulaExpr),
    Ln(FormulaExpr),
    Log10(FormulaExpr),
    Div {
        left: FormulaExpr,
        right: FormulaExpr,
        #[serde(default)]
        by_zero_default: Option<f32>,
    },
    Pow {
        base: FormulaExpr,
        exponent: FormulaExpr,
    },
    ExpDecay(DecayConfig),
    GaussDecay(DecayConfig),
    LinDecay(DecayConfig),
    /// 1 when the payload matches, else 0.
    Condition(FormulaCondition),
}

/// A decay of `x` away from `target`, worth `midpoint` at distance `scale`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DecayConfig {
    pub x: FormulaExpr,
    #[serde(default)]
    pub target: Option<FormulaExpr>,
    #[serde(default)]
    pub scale: Option<f32>,
    #[serde(default)]
    pub midpoint: Option<f32>,
}

/// `{ key, match }`: an exact match on a keyword, integer or boolean.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FormulaCondition {
    pub key: String,
    #[serde(rename = "match")]
    pub value: MatchScalar,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum MatchScalar {
    Bool(bool),
    Integer(i64),
    Keyword(String),
}

impl FormulaExpr {
    pub fn validate(&self, at: &str) -> Result<()> {
        let FormulaExpr::Op(op) = self else {
            return Ok(());
        };
        match op.as_ref() {
            FormulaOp::Sum(v) | FormulaOp::Mult(v) | FormulaOp::Max(v) | FormulaOp::Min(v) => {
                if v.is_empty() {
                    bail!("{at}: an operation over a list needs at least one operand");
                }
                v.iter().try_for_each(|e| e.validate(at))
            }
            FormulaOp::Neg(e)
            | FormulaOp::Abs(e)
            | FormulaOp::Sqrt(e)
            | FormulaOp::Exp(e)
            | FormulaOp::Ln(e)
            | FormulaOp::Log10(e) => e.validate(at),
            FormulaOp::Div { left, right, .. } => {
                left.validate(at)?;
                right.validate(at)
            }
            FormulaOp::Pow { base, exponent } => {
                base.validate(at)?;
                exponent.validate(at)
            }
            FormulaOp::ExpDecay(d) | FormulaOp::GaussDecay(d) | FormulaOp::LinDecay(d) => {
                if let Some(s) = d.scale
                    && s <= 0.0
                {
                    bail!("{at}: a decay's `scale` must be > 0; got {s}");
                }
                if let Some(m) = d.midpoint
                    && !(m > 0.0 && m < 1.0)
                {
                    bail!("{at}: a decay's `midpoint` must be in (0, 1); got {m}");
                }
                d.x.validate(at)?;
                d.target.as_ref().map_or(Ok(()), |t| t.validate(at))
            }
            FormulaOp::Condition(_) => Ok(()),
        }
    }

    pub fn to_expression(&self) -> Expression {
        let op = match self {
            FormulaExpr::Constant(c) => return Expression::constant(*c),
            FormulaExpr::Variable(v) => return Expression::variable(v.clone()),
            FormulaExpr::Op(op) => op.as_ref(),
        };
        let all =
            |v: &Vec<FormulaExpr>| v.iter().map(FormulaExpr::to_expression).collect::<Vec<_>>();
        let decay = |d: &DecayConfig| DecayParamsExpression {
            x: Some(Box::new(d.x.to_expression())),
            target: d.target.as_ref().map(|t| Box::new(t.to_expression())),
            scale: d.scale,
            midpoint: d.midpoint,
        };
        match op {
            FormulaOp::Sum(v) => Expression::sum_with(all(v)),
            FormulaOp::Mult(v) => Expression::mult_with(all(v)),
            FormulaOp::Max(v) => Expression::max_with(all(v)),
            FormulaOp::Min(v) => Expression::min_with(all(v)),
            FormulaOp::Neg(e) => Expression::neg(e.to_expression()),
            FormulaOp::Abs(e) => Expression::abs(e.to_expression()),
            FormulaOp::Sqrt(e) => Expression::sqrt(e.to_expression()),
            FormulaOp::Exp(e) => Expression::exp(e.to_expression()),
            FormulaOp::Ln(e) => Expression::ln(e.to_expression()),
            FormulaOp::Log10(e) => Expression::log10(e.to_expression()),
            FormulaOp::Div {
                left,
                right,
                by_zero_default,
            } => Expression::div_with(
                left.to_expression(),
                right.to_expression(),
                *by_zero_default,
            ),
            FormulaOp::Pow { base, exponent } => {
                Expression::pow_with(base.to_expression(), exponent.to_expression())
            }
            FormulaOp::ExpDecay(d) => Expression::exp_decay(decay(d)),
            FormulaOp::GaussDecay(d) => Expression::gauss_decay(decay(d)),
            FormulaOp::LinDecay(d) => Expression::lin_decay(decay(d)),
            FormulaOp::Condition(c) => Expression::condition(Condition::matches(
                c.key.clone(),
                match &c.value {
                    MatchScalar::Bool(b) => MatchValue::Boolean(*b),
                    MatchScalar::Integer(i) => MatchValue::Integer(*i),
                    // Explicit: the client's `From<String>` makes a string with
                    // whitespace a full-text match.
                    MatchScalar::Keyword(s) => MatchValue::Keyword(s.clone()),
                },
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qdrant_client::qdrant::expression::Variant;

    fn parse(yaml: &str) -> FormulaConfig {
        serde_yaml::from_str(yaml).unwrap()
    }

    #[test]
    fn a_formula_maps_numbers_strings_and_operations_onto_expressions() {
        let cfg = parse(
            "expression: { sum: [ \"$score\", { mult: [ 0.5, price ] }, \
             { exp_decay: { x: age, target: 0, scale: 10 } }, \
             { condition: { key: tag, match: red apple } } ] }\n\
             defaults: { price: 0 }\ncandidates: 100\n",
        );
        cfg.validate("r").unwrap();
        let formula = cfg.to_formula();
        let Some(Variant::Sum(sum)) = formula.expression.unwrap().variant else {
            panic!("a sum")
        };
        assert_eq!(sum.sum.len(), 4);
        assert_eq!(sum.sum[0], Expression::variable("$score"));
        let Some(Variant::Mult(mult)) = &sum.sum[1].variant else {
            panic!("a mult")
        };
        assert_eq!(
            mult.mult,
            vec![Expression::constant(0.5), Expression::variable("price")]
        );
        let Some(Variant::ExpDecay(decay)) = &sum.sum[2].variant else {
            panic!("a decay")
        };
        assert_eq!(decay.scale, Some(10.0));
        assert_eq!(
            sum.sum[3],
            Expression::condition(Condition::matches(
                "tag",
                MatchValue::Keyword("red apple".into())
            ))
        );
        assert!(formula.defaults.contains_key("price"));
    }

    #[test]
    fn a_formula_refuses_what_qdrant_would() {
        for (yaml, says) in [
            ("expression: 1\ncandidates: 0\n", "candidates"),
            (
                "expression: { sum: [] }\ncandidates: 5\n",
                "at least one operand",
            ),
            (
                "expression: { lin_decay: { x: a, scale: 0 } }\ncandidates: 5\n",
                "scale",
            ),
            (
                "expression: { gauss_decay: { x: a, midpoint: 1 } }\ncandidates: 5\n",
                "midpoint",
            ),
        ] {
            let err = parse(yaml).validate("r").unwrap_err().to_string();
            assert!(err.contains(says), "{yaml}: {err}");
        }
        assert!(
            serde_yaml::from_str::<FormulaConfig>("expression: { nope: 1 }\ncandidates: 5\n")
                .is_err()
        );
    }

    #[test]
    fn mmr_sends_what_is_set_and_refuses_out_of_range() {
        let m: MmrConfig = serde_yaml::from_str("diversity: 0.3\ncandidates_limit: 50\n").unwrap();
        m.validate("r").unwrap();
        let mmr = m.to_mmr();
        assert_eq!((mmr.diversity, mmr.candidates_limit), (Some(0.3), Some(50)));
        let bare: MmrConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(bare.to_mmr().diversity, None);
        for (yaml, says) in [
            ("diversity: 1.5\n", "[0, 1]"),
            ("candidates_limit: 0\n", "> 0"),
        ] {
            let m: MmrConfig = serde_yaml::from_str(yaml).unwrap();
            assert!(m.validate("r").unwrap_err().to_string().contains(says));
        }
    }
}
