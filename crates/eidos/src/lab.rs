use anyhow::{Result, bail};
use eidos_runtime::{
    core::{
        belief::{BeliefState, FrameBelief},
        graph::AbstractionGraph,
        ir::*,
        questioner::Intervention,
    },
    ledger::Session,
    oracle::{Measurement, Oracle, OracleResult},
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Noisy,
    Phase,
    Compo,
    Spec,
}
impl Domain {
    pub const ALL: [Self; 4] = [Self::Noisy, Self::Phase, Self::Compo, Self::Spec];
    pub fn name(self) -> &'static str {
        match self {
            Self::Noisy => "Noisy-BOED",
            Self::Phase => "PhaseShift-Physics",
            Self::Compo => "CompoLib-Synth",
            Self::Spec => "SpecDisambig",
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|d| d.name() == s)
            .ok_or_else(|| anyhow::anyhow!("unknown domain {s}"))
    }
    pub fn noise(self) -> NoiseModel {
        if self == Self::Noisy {
            NoiseModel::Gaussian { sigma: 0.48 }
        } else {
            NoiseModel::Exact
        }
    }
    pub fn candidates(self) -> Vec<Intervention> {
        let points: Vec<_> = match self {
            Self::Noisy => (-8..=8).map(|i| i as f64 * 0.5).collect(),
            Self::Phase => (0..=8).map(f64::from).collect(),
            Self::Compo => (-3..=3).map(|i| i as f64 / 8.).collect(),
            Self::Spec => (0..=7).map(f64::from).collect(),
        };
        points
            .into_iter()
            .map(|x| Intervention {
                action: input(x),
                cost: 1.,
            })
            .collect()
    }
    pub fn setup(self) -> Result<(Session, AbstractionGraph, BeliefState)> {
        let mut graph = AbstractionGraph::default();
        let mut beliefs = BeliefState::default();
        let (nodes, active, priority, budget) = match self {
            Self::Noisy => {
                let nodes = noisy_nodes()?;
                let id = beliefs.insert(
                    self.name(),
                    FrameBelief::new(self.name(), &nodes, 0.02, 0.03)?,
                );
                (nodes, id, vec![], 14.)
            }
            Self::Phase => {
                let node =
                    Abstraction::symbolic("Linear response", "(* 2 x)", ScopePredicate::default())?;
                let id = beliefs.insert(
                    self.name(),
                    FrameBelief::new(self.name(), std::slice::from_ref(&node), 0.02, 0.05)?,
                );
                let mut nodes = vec![node];
                nodes.extend(compo_nodes(3)?);
                (
                    nodes,
                    id,
                    vec![0., 1., 2., 4., 5., 6., 2.75, 3.25, 7.]
                        .into_iter()
                        .map(input)
                        .collect(),
                    10.,
                )
            }
            Self::Compo => {
                let nodes = compo_nodes(2)?;
                let id = beliefs.insert(
                    self.name(),
                    FrameBelief::new(self.name(), &nodes[..1], 0.02, 0.05)?,
                );
                (nodes, id, vec![input(0.25), input(-0.25), input(0.375)], 3.)
            }
            Self::Spec => {
                let nodes = spec_nodes(5)?;
                let id = beliefs.insert(self.name(), spec_frame(&nodes)?);
                (nodes, id, vec![], 5.)
            }
        };
        graph.apply(&LibraryDelta::compose(nodes))?;
        Ok((
            Session {
                domain: self.name().into(),
                budget,
                initial_mdl: graph.total_mdl(),
                active_frame: active,
                priority_actions: priority,
            },
            graph,
            beliefs,
        ))
    }
}

pub fn noisy_nodes() -> Result<Vec<Abstraction>> {
    symbolic(&[
        ("Saturating growth", "(- (/ 2 (+ 1 (exp (- x)))) 1)"),
        ("Oscillatory response", "(sin (* 0.8 x))"),
        (
            "Damped oscillation",
            "(/ (sin (* 0.8 x)) (+ 1 (* 0.12 (^ x 2))))",
        ),
        ("Linear response", "(* 0.25 x)"),
    ])
}
pub fn phase_value(x: f64, boundary: f64, slope: f64) -> f64 {
    if x < boundary { 2. * x } else { slope * x + 1. }
}

pub fn compo_nodes(variation: usize) -> Result<Vec<Abstraction>> {
    (0..6).map(|i| compo_node(i, i + variation)).collect()
}
pub fn compo_node(task: usize, k: usize) -> Result<Abstraction> {
    let base = format!("(sin (exp (abs (+ x (/ {k} 16)))))");
    Abstraction::symbolic(
        &format!("Response task {}", task + 1),
        &format!("(+ 0 (+ {base} (* {k} x)))"),
        ScopePredicate::default(),
    )
}
pub fn compo_value(x: f64, k: usize) -> f64 {
    (x + k as f64 / 16.).abs().exp().sin() + k as f64 * x
}

pub fn spec_nodes(special: usize) -> Result<Vec<Abstraction>> {
    symbolic(&[
        ("Default permit", "1"),
        ("Conditional permit", &format!("(if (= x {special}) 0 1)")),
        ("Default deny", "0"),
    ])
}
pub fn spec_frame(nodes: &[Abstraction]) -> Result<FrameBelief> {
    let mut frame = FrameBelief::new("Rule specification", nodes, 0., 0.03)?;
    frame.log_posteriors.insert(nodes[2].id, 0.06f64.ln());
    frame.normalize();
    Ok(frame)
}
fn symbolic(items: &[(&str, &str)]) -> Result<Vec<Abstraction>> {
    items
        .iter()
        .map(|(name, e)| Abstraction::symbolic(name, e, ScopePredicate::default()))
        .collect()
}
pub struct LabOracle {
    pub domain: Domain,
    pub step: u64,
}
#[async_trait::async_trait]
impl Oracle for LabOracle {
    async fn execute(&self, question: &Question) -> OracleResult {
        OracleResult {
            measurement: self.measure(question),
            artifacts: vec![],
        }
    }
}
impl LabOracle {
    fn measure(&self, q: &Question) -> Result<Measurement> {
        let Some(x) = q.action.get("x").and_then(Value::number) else {
            bail!("missing intervention x");
        };
        let outcome = match self.domain {
            Domain::Phase => phase_value(x, 3., 3.),
            Domain::Compo => compo_value(x, 2),
            Domain::Spec => {
                if x == 5. {
                    0.
                } else {
                    1.
                }
            }
            Domain::Noisy => {
                let mut rng = ChaCha8Rng::seed_from_u64(self.step + 41);
                (0.8 * x).sin() + Normal::new(0., 0.48)?.sample(&mut rng)
            }
        };
        Ok(Measurement {
            outcome: Value::Float(outcome),
            noise_model: self.domain.noise(),
        })
    }
}
