use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentHash(#[serde(with = "hex")] pub [u8; 32]);

mod hex {
    use serde::{Deserialize, Deserializer, Serializer, de::Error};

    pub fn serialize<S: Serializer>(bytes: &[u8; 32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&blake3::Hash::from_bytes(*bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 32], D::Error> {
        Ok(*blake3::Hash::from_hex(&String::deserialize(deserializer)?)
            .map_err(D::Error::custom)?
            .as_bytes())
    }
}

impl ContentHash {
    pub fn digest(bytes: &[u8]) -> Self {
        Self(blake3::derive_key("eidos v0.3 artifact", bytes))
    }

    pub fn of(value: &impl Serialize) -> Result<Self> {
        Self::canonical("eidos v0.3 canonical content", value)
    }

    pub(crate) fn canonical(domain: &str, value: &impl Serialize) -> Result<Self> {
        fn normalize(value: Value) -> Value {
            match value {
                Value::Object(fields) => {
                    let mut fields: Vec<_> = fields.into_iter().collect();
                    fields.sort_unstable_by(|left, right| left.0.cmp(&right.0));
                    Value::Object(
                        fields
                            .into_iter()
                            .map(|(key, value)| (key, normalize(value)))
                            .collect(),
                    )
                }
                Value::Array(items) => Value::Array(items.into_iter().map(normalize).collect()),
                Value::Number(number) if number.is_f64() && number.as_f64() == Some(0.0) => {
                    Value::from(0.0)
                }
                other => other,
            }
        }
        Ok(Self(blake3::derive_key(
            domain,
            &serde_json::to_vec(&normalize(serde_json::to_value(value)?))?,
        )))
    }
}

macro_rules! identifier {
    ($name:ident) => {
        #[derive(
            Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub ContentHash);
    };
}

identifier!(NodeId);
identifier!(EdgeId);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScopeSpec {
    pub condition: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "spec", rename_all = "snake_case")]
pub enum GrounderSpec {
    WasmExpr(String),
    PythonScript(String),
    PyroModel(String),
    ParametricModel(Value),
    FormalCheck(String),
    Qualitative(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvidenceOutcome {
    Measurement { value: Value },
    StatTest { statistic: f64, p_value: f64 },
    FormalResult { holds: bool },
    InfraError { message: String },
    EstimatorCollapse { message: String },
}

impl EvidenceOutcome {
    pub fn is_scientific(&self) -> bool {
        !matches!(
            self,
            Self::InfraError { .. } | Self::EstimatorCollapse { .. }
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AbstractionCertificate {
    pub fidelity_delta_ll: f64,
    pub complexity_before: f64,
    pub complexity_after: f64,
    pub max_ll_drop: f64,
}

impl AbstractionCertificate {
    pub fn passes_gate(&self) -> bool {
        self.fidelity_delta_ll.is_finite()
            && self.max_ll_drop.is_finite()
            && self.max_ll_drop >= 0.0
            && self.fidelity_delta_ll >= -self.max_ll_drop
            && self.complexity_before.is_finite()
            && self.complexity_after >= 0.0
            && self.complexity_after < self.complexity_before
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptSpec {
    pub intuition: String,
    pub holds_when: String,
    pub breaks_when: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeKind {
    Observable {
        schema: Value,
        unit: Option<String>,
    },
    Literature {
        source: String,
        external_id: String,
        url: String,
        title: String,
        year: Option<u16>,
        authors: Vec<String>,
        abstract_snippet: Option<String>,
    },
    Hypothesis {
        statement: String,
        scope: ScopeSpec,
        grounder: GrounderSpec,
    },
    Concept {
        spec: ConceptSpec,
        members: Vec<NodeId>,
        abstraction_certificate: Option<AbstractionCertificate>,
        anomaly_ids: Vec<NodeId>,
        affected_edges: Vec<EdgeId>,
    },
    Evidence {
        trial_id: ContentHash,
        outcome: EvidenceOutcome,
        artifact_hash: ContentHash,
        summary: String,
    },
}

impl NodeKind {
    pub(crate) fn validate(&self) -> Result<()> {
        let nonempty = |value: &str| !value.trim().is_empty();
        match self {
            Self::Hypothesis {
                statement,
                scope,
                grounder,
            } => {
                ensure!(
                    nonempty(statement) && nonempty(&scope.condition),
                    "empty hypothesis or scope"
                );
                let valid = match grounder {
                    GrounderSpec::ParametricModel(spec) => spec.is_object(),
                    GrounderSpec::WasmExpr(spec)
                    | GrounderSpec::PythonScript(spec)
                    | GrounderSpec::PyroModel(spec)
                    | GrounderSpec::FormalCheck(spec)
                    | GrounderSpec::Qualitative(spec) => nonempty(spec),
                };
                ensure!(valid, "missing grounder specification");
            }
            Self::Concept { spec, .. } => {
                ensure!(
                    nonempty(&spec.intuition) && nonempty(&spec.holds_when),
                    "empty concept or scope"
                );
            }
            Self::Literature {
                source,
                external_id,
                url,
                title,
                ..
            } => {
                ensure!(
                    nonempty(source)
                        && nonempty(external_id)
                        && nonempty(title)
                        && url.starts_with("https://")
                        && url.len() > 8,
                    "incomplete literature provenance"
                );
            }
            Self::Evidence {
                outcome: EvidenceOutcome::StatTest { statistic, p_value },
                ..
            } => {
                ensure!(
                    statistic.is_finite() && (0.0..=1.0).contains(p_value),
                    "invalid statistical test"
                );
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "reference", rename_all = "snake_case")]
pub enum EdgeGrounding {
    Statistical(NodeId),
    Executable(NodeId),
    Formal(NodeId),
    Literature(NodeId),
    Proposed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EdgeKind {
    Causal {
        strength: Option<f64>,
        grounding: EdgeGrounding,
    },
    DependsOn {
        grounding: EdgeGrounding,
    },
    Supports {
        log_likelihood: Option<f64>,
        weight: f64,
        witness: ContentHash,
    },
    Refutes {
        residual: Option<f64>,
        hard_falsification: bool,
        witness: ContentHash,
    },
    CompetesWith {
        divergence_query: Option<Value>,
        rationale: String,
    },
    Abstracts {
        fidelity_score: f64,
        complexity_saved: f64,
    },
    SplitsScope {
        condition: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    pub source: NodeId,
    pub target: NodeId,
    pub kind: EdgeKind,
}
