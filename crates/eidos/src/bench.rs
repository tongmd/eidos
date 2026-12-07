use crate::lab::{self, Domain};
use anyhow::{Result, ensure};
use eidos_runtime::{
    core::{
        belief::{BeliefState, FrameBelief},
        evaluator::{Evaluator, agrees},
        graph::AbstractionGraph,
        ir::*,
        questioner::{Design, Intervention, Questioner},
        reorganizer::{Reorganizer, regression},
    },
    triggers::{TriggerKind, Triggers},
};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Full,
    Random,
    NoReorg,
    Uniform,
}
impl Method {
    const ALL: [Self; 4] = [Self::Full, Self::Random, Self::NoReorg, Self::Uniform];
    fn name(self) -> &'static str {
        match self {
            Self::Full => "Eidos (Full Wake–Sleep)",
            Self::Random => "Random Sampling",
            Self::NoReorg => "No-Reorg (Bayesian Only)",
            Self::Uniform => "Uniform-Query (No BOED)",
        }
    }
    fn active(self) -> bool {
        matches!(self, Self::Full | Self::NoReorg)
    }
    fn sleeps(self) -> bool {
        matches!(self, Self::Full | Self::Uniform)
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Report {
    pub episodes: usize,
    pub seed: u64,
    pub suites: Vec<Suite>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Suite {
    pub name: String,
    pub methods: Vec<Metrics>,
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Metrics {
    pub method: String,
    #[serde(flatten)]
    pub metrics: ScientificMetrics,
    pub steps: u64,
    pub steps_per_second: f64,
    pub ms_per_step: f64,
}
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScientificMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_efficiency_auc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ece: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_query_cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovery_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_recovery_latency: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mdl_compression_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub one_shot_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hard_falsification_accuracy: Option<f64>,
}
#[derive(Default)]
struct Episode {
    steps: u64,
    score: f64,
    bins: [(usize, f64, usize); 10],
    latency: Option<u64>,
    correct: u64,
    total: u64,
}
pub fn run(episodes: usize, seed: u64) -> Result<Report> {
    ensure!(episodes > 0, "episodes must be positive");
    let mut suites = Vec::new();
    for domain in Domain::ALL {
        let mut methods = Vec::new();
        for method in Method::ALL {
            let clock = Instant::now();
            let rows: Vec<_> = (0..episodes)
                .into_par_iter()
                .map(|i| {
                    let seed = seed.wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15));
                    match domain {
                        Domain::Noisy => noisy(seed, method),
                        Domain::Phase => phase(seed, method),
                        Domain::Compo => compo(seed, method),
                        Domain::Spec => spec(seed, method),
                    }
                })
                .collect::<Result<_>>()?;
            let seconds = clock.elapsed().as_secs_f64().max(1e-9);
            let steps = rows.iter().map(|r| r.steps).sum::<u64>();
            let mean = rows.iter().map(|r| r.score).sum::<f64>() / episodes as f64;
            let mut metrics = ScientificMetrics::default();
            match domain {
                Domain::Noisy => {
                    let mut bins = [(0, 0., 0); 10];
                    for r in &rows {
                        for (a, b) in bins.iter_mut().zip(r.bins) {
                            a.0 += b.0;
                            a.1 += b.1;
                            a.2 += b.2;
                        }
                    }
                    metrics.ece = Some(
                        bins.iter()
                            .map(|(_, confidence, hits)| (confidence - *hits as f64).abs())
                            .sum::<f64>()
                            / (episodes * NOISY_BUDGET) as f64,
                    );
                    metrics.sample_efficiency_auc = Some(mean);
                    metrics.mean_query_cost = Some(steps as f64 / episodes as f64);
                }
                Domain::Phase => {
                    let recovered: Vec<_> = rows.iter().filter_map(|r| r.latency).collect();
                    metrics.recovery_rate = Some(recovered.len() as f64 / episodes as f64);
                    if !recovered.is_empty() {
                        metrics.mean_recovery_latency =
                            Some(recovered.iter().sum::<u64>() as f64 / recovered.len() as f64);
                    }
                }
                Domain::Compo => metrics.mdl_compression_ratio = Some(mean),
                Domain::Spec => {
                    metrics.one_shot_rate = Some(mean);
                    metrics.hard_falsification_accuracy = Some(
                        rows.iter().map(|r| r.correct).sum::<u64>() as f64
                            / rows.iter().map(|r| r.total).sum::<u64>() as f64,
                    );
                }
            }
            methods.push(Metrics {
                method: method.name().into(),
                metrics,
                steps,
                steps_per_second: steps as f64 / seconds,
                ms_per_step: 1000. * seconds / steps as f64,
            });
        }
        suites.push(Suite {
            name: domain.name().into(),
            methods,
        });
    }
    Ok(Report {
        episodes,
        seed,
        suites,
    })
}
fn setup(nodes: &[Abstraction]) -> Result<AbstractionGraph> {
    let mut graph = AbstractionGraph::default();
    graph.apply(&LibraryDelta::compose(nodes.to_vec()))?;
    Ok(graph)
}
fn query(nodes: &[Abstraction], action: Inputs) -> Result<Question> {
    Question::new(
        nodes.iter().map(|n| n.id).collect(),
        action,
        0.,
        1.,
        "Benchmark intervention",
    )
}
fn observe(q: &Question, y: f64, noise: NoiseModel, step: u64) -> Result<Observation> {
    Observation::new(q.action.clone(), Value::Float(y), noise, step, None)
}
const NOISY_BUDGET: usize = 14;
fn noisy(seed: u64, method: Method) -> Result<Episode> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let nodes = lab::noisy_nodes()?;
    let actual = rng.gen_range(0..nodes.len());
    let truth = nodes[actual].id;
    let raw = setup(&nodes)?;
    let mut graph = raw.clone();
    let mut truth_id = Some(truth);
    let mut frame = FrameBelief::new("response", &nodes, 0.02, 0.03)?;
    let mut history = Vec::new();
    let candidates = Domain::Noisy.candidates();
    let validation = [-3.75, -2.25, -0.75, 0.75, 2.25, 3.75].map(input);
    let noise = Domain::Noisy.noise();
    let errors: Vec<_> = (0..NOISY_BUDGET)
        .map(|_| Normal::new(0., 0.48).unwrap().sample(&mut rng))
        .collect();
    let mut row = Episode::default();
    let mut stopped = false;
    let queries = Questioner {
        outer: 32,
        inner: 32,
        ..Questioner::default()
    };
    for (i, &error) in errors.iter().enumerate() {
        if !stopped {
            let q = if method.active() {
                let design = queries.select(
                    &graph,
                    &frame,
                    Design {
                        candidates: &candidates,
                        noise: &noise,
                        budget: (NOISY_BUDGET - i) as f64,
                        seed: seed.wrapping_add(i as u64),
                        exhaustive: false,
                    },
                )?;
                stopped = design.stop.is_some();
                if stopped {
                    None
                } else {
                    design.ranking.into_iter().next()
                }
            } else {
                let index = if method == Method::Random {
                    rng.gen_range(0..candidates.len())
                } else {
                    (i * 7) % candidates.len()
                };
                Some(Question::new(
                    frame.log_posteriors.keys().copied().collect(),
                    candidates[index].action.clone(),
                    0.,
                    1.,
                    "Baseline intervention",
                )?)
            };
            if let Some(q) = q {
                let y = raw.predict(truth, &q.action)?.unwrap() + error;
                let obs = observe(&q, y, noise.clone(), i as u64)?;
                let before = frame.clone();
                let items = Evaluator::default().evaluate(&graph, &q, &obs, &[]);
                for item in &items {
                    frame.apply(item);
                }
                frame.record_step(0.005);
                history.push(obs);
                row.steps += 1;
                let triggers = Triggers::default().detect(
                    &before,
                    &frame,
                    &graph,
                    &items,
                    q.expected_info_gain,
                );
                if method.sleeps() && !triggers.is_empty() {
                    if let Some(delta) = Reorganizer::equiv_rewrite(&graph)? {
                        let mut trial = graph.clone();
                        trial.apply(&delta)?;
                        if regression(&graph, &trial, &delta, &history) {
                            if let Some(id) = truth_id {
                                truth_id = Some(delta.replaced_map.get(&id).copied().unwrap_or(id));
                            }
                            frame.migrate(&delta);
                            graph = trial;
                        }
                    }
                    let mut beliefs = BeliefState::default();
                    beliefs.insert("response", frame.clone());
                    if let Some(delta) =
                        Reorganizer::prune(&graph, &beliefs, 4, &Default::default())?
                    {
                        graph.apply(&delta)?;
                        frame.migrate(&delta);
                    }
                }
            }
        }
        for x in &validation {
            let actual = raw.predict(truth, x)?.unwrap();
            let predicted = frame
                .log_posteriors
                .iter()
                .map(|(&id, p)| graph.predict(id, x).map(|y| y.unwrap() * p.exp()))
                .sum::<Result<f64>>()?;
            row.score += f64::from((predicted - actual).abs() <= 0.25)
                / (validation.len() * NOISY_BUDGET) as f64;
        }
        let (id, confidence) = frame
            .log_posteriors
            .iter()
            .map(|(&id, p)| (Some(id), p.exp()))
            .chain([(None, frame.unexplained_mass)])
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let bin = &mut row.bins[((confidence * 10.) as usize).min(9)];
        bin.0 += 1;
        bin.1 += confidence;
        bin.2 += usize::from(id.is_some() && id == truth_id);
    }
    Ok(row)
}

fn phase(seed: u64, method: Method) -> Result<Episode> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let boundary = rng.gen_range(3..=6) as f64 + 0.5;
    let slope = rng.gen_range(3..=5) as f64;
    let node = Abstraction::symbolic("linear", "(* 2 x)", ScopePredicate::default())?;
    let graph = setup(std::slice::from_ref(&node))?;
    let mut frame = FrameBelief::new("phase", std::slice::from_ref(&node), 0.02, 0.05)?;
    let mut order: Vec<_> = (-1..=11).map(f64::from).collect();
    if method == Method::Random {
        order.shuffle(&mut rng);
    }
    if method == Method::Uniform {
        order.rotate_left(usize::try_from(seed % 13)?);
    }
    if method.active() {
        order = vec![0., 11., 1., 10., 2., 9., 5., 6., 4., 7., 3., 8., -1.];
    }
    let mut row = Episode::default();
    let mut history = Vec::new();
    let mut onset = None;
    for x in order {
        row.steps += 1;
        let q = query(std::slice::from_ref(&node), input(x))?;
        let obs = observe(
            &q,
            lab::phase_value(x, boundary, slope),
            NoiseModel::Exact,
            row.steps,
        )?;
        let feedback = Evaluator::default().evaluate(&graph, &q, &obs, &[]);
        let before = frame.clone();
        for event in &feedback {
            frame.apply(event);
        }
        let diagnostics = Triggers::default().detect(&before, &frame, &graph, &feedback, 0.);
        if diagnostics.iter().any(|d| d.kind == TriggerKind::Anomaly) {
            onset.get_or_insert(row.steps);
        }
        history.push(obs);
        if let Some(start) = onset
            && method.sleeps()
            && let Some(delta) = Reorganizer::split_scope(&graph, node.id, &history)?
        {
            let mut trial = graph.clone();
            trial.apply(&delta)?;
            let mut correct = true;
            for x in -2..=12 {
                let x = x as f64;
                let y = lab::phase_value(x, boundary, slope);
                let predictions: Vec<_> = delta
                    .added
                    .iter()
                    .filter_map(|n| trial.predict(n.id, &input(x)).ok().flatten())
                    .collect();
                correct &= predictions.len() == 1 && agrees(predictions[0], y);
            }
            if correct {
                row.latency = Some(row.steps - start);
                break;
            }
        }
    }
    Ok(row)
}

fn compo(seed: u64, method: Method) -> Result<Episode> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut hidden: Vec<_> = (1..=12).collect();
    hidden.shuffle(&mut rng);
    let mut learned = Vec::new();
    let mut row = Episode::default();
    let mut history = Vec::new();
    let candidates = Domain::Compo.candidates();
    for (task, &k) in hidden.iter().take(6).enumerate() {
        let nodes = (1..=12)
            .map(|p| lab::compo_node(task, p))
            .collect::<Result<Vec<_>>>()?;
        let search = setup(&nodes)?;
        let mut frame = FrameBelief::new("task", &nodes, 0.02, 0.05)?;
        for (i, point) in candidates.iter().enumerate() {
            let question = if method.active() {
                let design = Questioner::default().select(
                    &search,
                    &frame,
                    Design {
                        candidates: &candidates,
                        noise: &NoiseModel::Exact,
                        budget: 1.,
                        seed,
                        exhaustive: false,
                    },
                )?;
                if let Some(q) = design.ranking.into_iter().next() {
                    q
                } else {
                    query(&nodes, point.action.clone())?
                }
            } else {
                let index = if method == Method::Random {
                    rng.gen_range(0..candidates.len())
                } else {
                    (task + i + 1) % candidates.len()
                };
                query(&nodes, candidates[index].action.clone())?
            };
            let x = question.action["x"].number().unwrap();
            let obs = observe(
                &question,
                lab::compo_value(x, k),
                NoiseModel::Exact,
                row.steps,
            )?;
            for item in Evaluator::default().evaluate(&search, &question, &obs, &[]) {
                frame.apply(&item);
            }
            history.push(obs);
            row.steps += 1;
            if frame.log_posteriors.len() == 1 {
                break;
            }
        }
        ensure!(
            frame.log_posteriors.len() == 1 && frame.log_posteriors.contains_key(&nodes[k - 1].id),
            "library task identification failed"
        );
        learned.push(nodes[k - 1].clone());
    }
    let mut graph = setup(&learned)?;
    let raw = graph.total_mdl();
    if method.sleeps() {
        for operator in [Reorganizer::equiv_rewrite, Reorganizer::factorize] {
            if let Some(delta) = operator(&graph)? {
                let mut trial = graph.clone();
                trial.apply(&delta)?;
                ensure!(
                    regression(&graph, &trial, &delta, &history),
                    "library regression"
                );
                graph = trial;
            }
        }
    }
    row.score = raw / graph.total_mdl();
    Ok(row)
}

fn spec(seed: u64, method: Method) -> Result<Episode> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let special = rng.gen_range(1..=7);
    let actual = rng.gen_range(0..2);
    let mut nodes = lab::spec_nodes(special)?;
    nodes.truncate(2);
    let graph = setup(&nodes)?;
    let mut frame = FrameBelief::new("specification", &nodes, 0., 0.03)?;
    let points: Vec<_> = (0..=7)
        .map(|x| Intervention {
            action: input(x as f64),
            cost: 1.,
        })
        .collect();
    let q = if method.active() {
        Questioner::default()
            .select(
                &graph,
                &frame,
                Design {
                    candidates: &points,
                    noise: &NoiseModel::Exact,
                    budget: 1.,
                    seed,
                    exhaustive: true,
                },
            )?
            .ranking
            .remove(0)
    } else {
        let x = if method == Method::Random {
            rng.gen_range(0..8)
        } else {
            (seed % points.len() as u64) as usize
        };
        query(&nodes, points[x].action.clone())?
    };
    let x = q.action["x"].number().unwrap();
    let truth = match actual {
        0 => 1.,
        1 if x != special as f64 => 1.,
        _ => 0.,
    };
    let obs = observe(&q, truth, NoiseModel::Exact, 0)?;
    let mut row = Episode {
        steps: 1,
        ..Episode::default()
    };
    for f in Evaluator::default().evaluate(&graph, &q, &obs, &[]) {
        let (id, falsified) = match f.verdict {
            Verdict::Verified { abstraction_id } => (abstraction_id, false),
            Verdict::Falsified { abstraction_id, .. } => (abstraction_id, true),
            _ => continue,
        };
        let index = nodes.iter().position(|n| n.id == id).unwrap();
        let predicted = match index {
            0 => 1.,
            1 if x != special as f64 => 1.,
            _ => 0.,
        };
        row.correct += u64::from(falsified == (predicted != truth));
        row.total += 1;
        frame.apply(&f);
    }
    row.score = f64::from(
        frame.log_posteriors.len() == 1 && frame.log_posteriors.contains_key(&nodes[actual].id),
    );
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scientific_metrics_are_paired_and_deterministic() {
        let a = run(5, 42).unwrap();
        let b = run(5, 42).unwrap();
        for (a, b) in a.suites.iter().zip(b.suites) {
            assert_eq!(a.methods.len(), 4);
            for (a, b) in a.methods.iter().zip(b.methods) {
                assert_eq!(a.metrics, b.metrics);
                assert_eq!(a.steps, b.steps);
                assert!(a.steps_per_second.is_finite());
            }
        }
        assert_eq!(a.suites[1].methods[2].metrics.recovery_rate, Some(0.));
        assert!(
            a.suites[2].methods[0]
                .metrics
                .mdl_compression_ratio
                .unwrap()
                > 1.
        );
        assert_eq!(
            a.suites[3].methods[0].metrics.hard_falsification_accuracy,
            Some(1.)
        );
    }
}
