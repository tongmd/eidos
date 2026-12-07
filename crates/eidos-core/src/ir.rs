use crate::expr::Expr;
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt};

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct ContentHash(#[serde(with = "hex")] pub [u8; 32]);

mod hex {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};
    pub fn serialize<S: Serializer>(hash: &[u8; 32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&blake3::Hash::from_bytes(*hash).to_hex())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(d)?;
        Ok(*blake3::Hash::from_hex(s)
            .map_err(D::Error::custom)?
            .as_bytes())
    }
}

impl ContentHash {
    pub fn digest(bytes: &[u8]) -> Self {
        Self(*blake3::hash(bytes).as_bytes())
    }
    pub fn of(value: &impl Serialize) -> Result<Self> {
        Ok(Self::digest(&serde_json::to_vec(value)?))
    }
}
impl fmt::Display for ContentHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", blake3::Hash::from_bytes(self.0))
    }
}
pub type AbstractionId = ContentHash;
pub type ObservationId = ContentHash;
pub type QuestionId = ContentHash;
pub type FrameId = ContentHash;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Vec(Vec<Value>),
    Map(BTreeMap<String, Value>),
}
impl Value {
    pub fn number(&self) -> Option<f64> {
        match self {
            Self::Bool(b) => Some(u8::from(*b).into()),
            Self::Int(x) => Some(*x as f64),
            Self::Float(x) if x.is_finite() => Some(*x),
            _ => None,
        }
    }
}
pub type Inputs = BTreeMap<String, Value>;
pub fn input(x: f64) -> Inputs {
    BTreeMap::from([("x".into(), Value::Float(x))])
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ReprPayload {
    SymbolicExpr(String),
    ProgramAst(Vec<u8>),
    LogicFormula(String),
    CausalGraph {
        nodes: Vec<String>,
        edges: Vec<(usize, usize, String)>,
    },
    EmpiricalClaim(String),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum NoiseModel {
    Exact,
    Gaussian { sigma: f64 },
    Bernoulli { flip_prob: f64 },
    Poisson,
    Custom(BTreeMap<String, f64>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ScopePredicate {
    pub formula: String,
}
impl Default for ScopePredicate {
    fn default() -> Self {
        Self {
            formula: "true".into(),
        }
    }
}
impl ScopePredicate {
    pub fn parse(formula: &str) -> Result<Self> {
        let expr = Expr::parse(formula)?;
        fn valid(expr: &Expr) -> bool {
            match expr {
                Expr::Atom(s) => matches!(s.as_str(), "true" | "false"),
                Expr::Apply(op, args) => match op.as_str() {
                    "and" | "or" => !args.is_empty() && args.iter().all(valid),
                    "not" => args.len() == 1 && valid(&args[0]),
                    "<" | "<=" | ">" | ">=" | "=" => {
                        args.len() == 2 && args.iter().all(|x| matches!(x, Expr::Atom(_)))
                    }
                    _ => false,
                },
            }
        }
        ensure!(valid(&expr), "invalid scope predicate");
        Ok(Self {
            formula: expr.to_string(),
        })
    }
    pub fn contains(&self, inputs: &Inputs) -> Result<bool> {
        Ok(
            Expr::parse(&self.formula)?.eval(inputs, &|_, _| bail!("library call in scope"))?
                != 0.0,
        )
    }
    pub fn and(&self, other: &Self) -> Self {
        Self {
            formula: format!("(and {} {})", self.formula, other.formula),
        }
    }
    pub fn complement(&self) -> Self {
        Self {
            formula: format!("(not {})", self.formula),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observation {
    pub id: ObservationId,
    pub intervention: Inputs,
    pub outcome: Value,
    pub noise_model: NoiseModel,
    pub attempt: u64,
    pub artifact: Option<ContentHash>,
}
impl Observation {
    pub fn new(
        intervention: Inputs,
        outcome: Value,
        noise_model: NoiseModel,
        attempt: u64,
        artifact: Option<ContentHash>,
    ) -> Result<Self> {
        let id = ContentHash::of(&(&intervention, &outcome, &noise_model, attempt, artifact))?;
        Ok(Self {
            id,
            intervention,
            outcome,
            noise_model,
            attempt,
            artifact,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Abstraction {
    pub id: AbstractionId,
    pub name: String,
    pub payload: ReprPayload,
    pub dependencies: Vec<AbstractionId>,
    pub parameters: Vec<String>,
    pub complexity: f64,
    pub scope: ScopePredicate,
    pub version: u32,
    pub parent_ids: Vec<AbstractionId>,
}
impl Abstraction {
    pub fn symbolic(name: &str, expr: &str, scope: ScopePredicate) -> Result<Self> {
        let expr = Expr::parse(expr)?;
        expr.validate()?;
        let mut node = Self {
            id: ContentHash::default(),
            name: name.into(),
            payload: ReprPayload::SymbolicExpr(expr.to_string()),
            dependencies: vec![],
            parameters: vec![],
            complexity: expr.bits(),
            scope,
            version: 1,
            parent_ids: vec![],
        };
        node.rehash()?;
        Ok(node)
    }
    pub fn rehash(&mut self) -> Result<()> {
        self.dependencies.sort_unstable();
        self.dependencies.dedup();
        self.parent_ids.sort_unstable();
        self.parent_ids.dedup();
        self.id = self.content_id()?;
        Ok(())
    }
    pub fn content_id(&self) -> Result<ContentHash> {
        ContentHash::of(&(
            &self.name,
            &self.payload,
            &self.dependencies,
            &self.parameters,
            self.complexity,
            &self.scope,
            self.version,
            &self.parent_ids,
        ))
    }
    pub fn expression(&self) -> Result<Expr> {
        match &self.payload {
            ReprPayload::SymbolicExpr(s) => Expr::parse(s),
            _ => bail!("{} has no symbolic evaluator", self.name),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    pub id: QuestionId,
    pub target_abstractions: Vec<AbstractionId>,
    pub action: Inputs,
    pub expected_info_gain: f64,
    pub cost: f64,
    pub rationale: String,
}
impl Question {
    pub fn new(
        target_abstractions: Vec<AbstractionId>,
        action: Inputs,
        expected_info_gain: f64,
        cost: f64,
        rationale: &str,
    ) -> Result<Self> {
        ensure!(
            cost.is_finite()
                && cost > 0.0
                && expected_info_gain.is_finite()
                && expected_info_gain >= 0.0,
            "invalid question score or cost"
        );
        let id = ContentHash::of(&(
            &target_abstractions,
            &action,
            expected_info_gain,
            cost,
            rationale,
        ))?;
        Ok(Self {
            id,
            target_abstractions,
            action,
            expected_info_gain,
            cost,
            rationale: rationale.into(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    Probabilistic {
        log_likelihoods: BTreeMap<AbstractionId, Option<f64>>,
        residual_log_likelihood: f64,
    },
    Verified {
        abstraction_id: AbstractionId,
    },
    Falsified {
        abstraction_id: AbstractionId,
        counterexample: Inputs,
        reason: String,
    },
    ExecutionError(String),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Feedback {
    pub question_id: QuestionId,
    pub observation: Option<Observation>,
    pub verdict: Verdict,
    pub artifacts: Vec<ContentHash>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DeltaOp {
    Compose,
    Factorize {
        primitive: AbstractionId,
        pattern: String,
    },
    EquivRewrite,
    SplitScope {
        original: AbstractionId,
        boundary_predicate: ScopePredicate,
        counterexamples: Vec<ObservationId>,
        held_out: Vec<ObservationId>,
    },
    Prune,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LibraryDelta {
    pub op: DeltaOp,
    pub added: Vec<Abstraction>,
    pub removed: Vec<AbstractionId>,
    pub replaced_map: BTreeMap<AbstractionId, AbstractionId>,
    pub mdl_gain: f64,
}
impl LibraryDelta {
    pub fn compose(added: Vec<Abstraction>) -> Self {
        Self {
            op: DeltaOp::Compose,
            added,
            removed: vec![],
            replaced_map: BTreeMap::new(),
            mdl_gain: 0.0,
        }
    }
}
