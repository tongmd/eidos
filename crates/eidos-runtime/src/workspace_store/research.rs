use super::{store::Workspace, *};
use anyhow::{Context, bail};
use eidos_infer::{
    NoiseModel, Prediction,
    abstraction::AbstractionAdvisor,
    belief::{HypothesisModel, LikelihoodUpdate, infer},
    curiosity::{QuestionKind, rank_questions},
};
use serde_json::json;
use std::collections::BTreeMap;

struct Preset {
    x: &'static str,
    y: &'static str,
    x_unit: &'static str,
    y_unit: &'static str,
    hypotheses: [(&'static str, Curve); 2],
    data: &'static [(f64, f64)],
    sigma: f64,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "family", rename_all = "snake_case")]
enum Curve {
    Linear { a: f64, b: f64 },
    Saturating { floor: f64, gain: f64, rate: f64 },
    Threshold { at: f64, low: f64, slope: f64 },
}

impl Curve {
    fn at(&self, x: f64) -> f64 {
        match *self {
            Self::Linear { a, b } => a + b * x,
            Self::Saturating { floor, gain, rate } => floor + gain * (1.0 - (-rate * x).exp()),
            Self::Threshold { at, low, slope } => low + slope * (x - at).max(0.0),
        }
    }
}

fn preset(name: &str) -> Result<Preset> {
    Ok(match name {
        "dna-promoter" => Preset {
            x: "Independent sample index",
            y: "Reporter fluorescence",
            x_unit: "index",
            y_unit: "arbitrary units",
            hypotheses: [
                (
                    "Reporter readings stay near a stable baseline",
                    Curve::Linear { a: 110.0, b: 0.0 },
                ),
                (
                    "Reporter readings drift across samples",
                    Curve::Linear { a: 102.0, b: 3.0 },
                ),
            ],
            data: &[
                (1., 107.),
                (2., 112.),
                (3., 110.),
                (4., 115.),
                (5., 108.),
                (6., 109.),
            ],
            sigma: 6.0,
        },
        "dugongs-growth" => Preset {
            x: "Age",
            y: "Body length",
            x_unit: "years",
            y_unit: "m",
            hypotheses: [
                (
                    "Body length approaches an adult plateau",
                    Curve::Saturating {
                        floor: 1.35,
                        gain: 1.55,
                        rate: 0.14,
                    },
                ),
                (
                    "Body length grows at a constant rate",
                    Curve::Linear { a: 1.49, b: 0.10 },
                ),
            ],
            data: &[
                (1., 1.50),
                (4., 2.02),
                (8., 2.42),
                (12., 2.63),
                (20., 2.85),
                (28., 2.90),
                (35., 2.91),
            ],
            sigma: 0.14,
        },
        "phase-transition" => Preset {
            x: "Reduced control parameter",
            y: "Order parameter",
            x_unit: "dimensionless",
            y_unit: "dimensionless",
            hypotheses: [
                (
                    "An ordered phase emerges above a threshold",
                    Curve::Threshold {
                        at: 0.0,
                        low: 0.02,
                        slope: 0.8,
                    },
                ),
                (
                    "The response changes smoothly at a constant rate",
                    Curve::Linear { a: 0.24, b: 0.38 },
                ),
            ],
            data: &[
                (-1., 0.01),
                (-0.5, 0.02),
                (0.5, 0.40),
                (-0.2, 0.03),
                (0.2, 0.18),
                (0.8, 0.66),
                (1., 0.83),
            ],
            sigma: 0.04,
        },
        "worldbank-gdp" => Preset {
            x: "Mean years of schooling",
            y: "GDP per capita",
            x_unit: "years",
            y_unit: "thousand USD",
            hypotheses: [
                (
                    "GDP per capita rises approximately linearly with schooling",
                    Curve::Linear { a: -10., b: 4. },
                ),
                (
                    "The association is weaker below a schooling threshold",
                    Curve::Threshold {
                        at: 6.,
                        low: 8.,
                        slope: 6.,
                    },
                ),
            ],
            data: &[
                (4., 4.8),
                (7., 12.5),
                (10., 29.),
                (12., 39.),
                (15., 62.),
                (16., 67.),
            ],
            sigma: 5.,
        },
        _ => bail!("unknown workspace preset {name}"),
    })
}

fn measurement(name: &str, (x, y): (f64, f64), sigma: f64) -> Result<NodeKind> {
    let value =
        json!({"x":x,"y":y,"sigma":sigma,"source":"simulated demonstration fixture","preset":name});
    Ok(NodeKind::Evidence {
        trial_id: ContentHash::of(&("preset sample", &value))?,
        artifact_hash: ContentHash::of(&value)?,
        outcome: EvidenceOutcome::Measurement { value },
        summary: format!("Simulated demonstration observation at {x}: {y}."),
    })
}

fn measurement_chart(graph: &EpistemicGraph, preset: &Preset) -> Option<DynamicVizSpec> {
    let mut points = graph
        .nodes()
        .iter()
        .filter_map(|(&id, node)| {
            let NodeKind::Evidence {
                outcome: EvidenceOutcome::Measurement { value },
                ..
            } = node
            else {
                return None;
            };
            Some((id, value["x"].as_f64()?, value["y"].as_f64()?))
        })
        .collect::<Vec<_>>();
    points.sort_by(|a, b| a.1.total_cmp(&b.1));
    if points.is_empty() {
        return None;
    }
    let observations = json!({
        "label": "Observations",
        "points": points.iter().map(|(id, x, y)| json!({"x": x, "y": y, "evidence_id": id})).collect::<Vec<_>>()
    });
    let mut series = vec![observations];
    let min_x = points.first()?.1;
    let max_x = points.last()?.1;
    if min_x < max_x {
        // Central 90% prediction interval for an observation under the preset's Gaussian noise.
        let half_width = 1.644_853_626_951_472_2 * preset.sigma;
        for (statement, curve) in &preset.hypotheses {
            let prediction_points = (0..=60)
                .map(|i| {
                    let x = min_x + (max_x - min_x) * f64::from(i) / 60.0;
                    let y = curve.at(x);
                    json!({"x": x, "y": y, "low": y - half_width, "high": y + half_width})
                })
                .collect::<Vec<_>>();
            series.push(json!({"label": statement, "kind": "fit", "points": prediction_points}));
        }
    }
    Some(DynamicVizSpec {
        chart_type: ChartType::CurveFit,
        title: format!("{} by {}", preset.y, preset.x),
        x_label: format!("{} ({})", preset.x, preset.x_unit),
        y_label: format!("{} ({})", preset.y, preset.y_unit),
        evidence_ids: points.iter().map(|point| point.0).collect(),
        series,
    })
}

pub(super) fn seed(name: Option<&str>) -> Result<Vec<WorkspaceOp>> {
    let Some(name) = name else {
        return Ok(vec![]);
    };
    let preset = preset(name)?;
    let mut graph = EpistemicGraph::default();
    let mut ops = vec![];
    let mut observables = Vec::new();
    for (label, unit) in [(preset.x, preset.x_unit), (preset.y, preset.y_unit)] {
        let node = NodeKind::Observable {
            schema: json!({"title":label,"type":"number"}),
            unit: Some(unit.into()),
        };
        observables.push(graph.add_node(node.clone())?);
        ops.push(WorkspaceOp::AddNode { node });
    }
    let mut hypotheses = Vec::new();
    for (statement, curve) in &preset.hypotheses {
        let node = NodeKind::Hypothesis {
            statement: (*statement).into(),
            scope: ScopeSpec {
                condition: "Within the demonstration domain".into(),
            },
            grounder: GrounderSpec::ParametricModel(serde_json::to_value(curve)?),
        };
        hypotheses.push(graph.add_node(node.clone())?);
        ops.push(WorkspaceOp::AddNode { node });
    }
    ops.push(WorkspaceOp::AddEdge {
        source: hypotheses[0],
        target: hypotheses[1],
        edge: EdgeKind::CompetesWith {
            divergence_query: None,
            rationale: "The candidate explanations predict different response curves.".into(),
        },
    });
    for &point in &preset.data[..3] {
        let evidence = measurement(name, point, preset.sigma)?;
        let evidence_id = graph.add_node(evidence.clone())?;
        ops.push(WorkspaceOp::RecordEvidence {
            evidence,
            link: None,
        });
        ops.push(WorkspaceOp::AddEdge {
            source: evidence_id,
            target: observables[1],
            edge: EdgeKind::DependsOn {
                grounding: EdgeGrounding::Statistical(evidence_id),
            },
        });
    }
    if let Some(visual) = measurement_chart(&graph, &preset) {
        ops.push(WorkspaceOp::AttachVisual { visual });
    }
    Ok(ops)
}

fn scope_matches(mut scope: &str, x: f64) -> bool {
    loop {
        if matches!(scope, "Within the demonstration domain" | "true") {
            return true;
        }
        let Some((parent, predicate)) = scope
            .strip_prefix('(')
            .and_then(|scope| scope.rsplit_once(") and "))
        else {
            return scope_test(scope, x).unwrap_or(false);
        };
        let Some(predicate) = predicate.strip_suffix(')') else {
            return false;
        };
        let (negate, predicate) = if let Some(predicate) = predicate.strip_prefix("not (") {
            (true, predicate)
        } else if let Some(predicate) = predicate.strip_prefix('(') {
            (false, predicate)
        } else {
            return false;
        };
        if scope_test(predicate, x).is_none_or(|holds| holds == negate) {
            return false;
        }
        scope = parent;
    }
}

fn scope_test(condition: &str, x: f64) -> Option<bool> {
    // A scoped preset has a single numeric input. Its label or x can be used here.
    for (symbol, compare) in [
        (">=", f64::ge as fn(&f64, &f64) -> bool),
        ("<=", f64::le),
        (">", f64::gt),
        ("<", f64::lt),
        ("=", f64::eq),
    ] {
        if let Some((label, value)) = condition.split_once(symbol)
            && !label.trim().is_empty()
            && let Ok(value) = value.trim().parse::<f64>()
            && value.is_finite()
        {
            return Some(compare(&x, &value));
        }
    }
    None
}

fn beliefs(graph: &EpistemicGraph) -> Result<BeliefReport> {
    let mut models = vec![];
    let mut curves = BTreeMap::new();
    for (&id, node) in graph.nodes() {
        if let NodeKind::Hypothesis {
            grounder, scope, ..
        } = node
        {
            let behavior = serde_json::to_vec(&(grounder, scope))?;
            models.push(HypothesisModel {
                id,
                behavior,
                code_bits: 1.0,
            });
            if let GrounderSpec::ParametricModel(spec) = grounder
                && let Ok(curve) = serde_json::from_value::<Curve>(spec.clone())
            {
                curves.insert(id, (curve, &scope.condition));
            }
        }
    }
    let mut updates = vec![];
    if !curves.is_empty() {
        for (&evidence_id, node) in graph.nodes() {
            let NodeKind::Evidence {
                outcome: EvidenceOutcome::Measurement { value },
                ..
            } = node
            else {
                continue;
            };
            let (Some(x), Some(y), Some(sigma)) = (
                value["x"].as_f64(),
                value["y"].as_f64(),
                value["sigma"].as_f64(),
            ) else {
                continue;
            };
            if sigma <= 0.0 {
                continue;
            }
            let noise = NoiseModel::Gaussian { sigma };
            let observed = crate::core::ir::Value::Float(y);
            let baseline_log_likelihood = crate::core::stats::baseline_log_prob(&noise, &observed)?;
            let model_log_likelihoods = models
                .iter()
                .map(|model| {
                    let result = curves
                        .get(&model.id)
                        .filter(|(_, scope)| scope_matches(scope, x))
                        .and_then(|(curve, _)| {
                            let mean = curve.at(x);
                            mean.is_finite().then_some(mean)
                        });
                    let score = match result {
                        Some(mean) => Prediction::Point(crate::core::ir::Value::Float(mean))
                            .log_prob(&noise, &observed)?,
                        None => baseline_log_likelihood,
                    };
                    Ok((model.id, score))
                })
                .collect::<Result<_>>()?;
            updates.push(LikelihoodUpdate {
                evidence_id,
                model_log_likelihoods,
                baseline_log_likelihood,
            });
        }
    }
    infer(graph, &models, &updates)
}

fn candidates(workspace: &Workspace, beliefs: &BeliefReport) -> Result<Vec<(usize, Question)>> {
    let Some(name) = workspace.info.request.preset.as_deref() else {
        return Ok(vec![]);
    };
    if labs::special(name) {
        return Ok(vec![]);
    }
    let preset = preset(name)?;
    let mut candidates = Vec::new();
    for (index, &(x, _)) in preset.data.iter().enumerate().skip(3) {
        if workspace.measured.contains(&index)
            || workspace
                .active_runs
                .values()
                .any(|r| r.candidate == Some(index))
        {
            continue;
        }
        let predictions = beliefs
            .log_posteriors
            .keys()
            .filter_map(|&id| {
                let NodeKind::Hypothesis {
                    grounder: GrounderSpec::ParametricModel(spec),
                    scope,
                    ..
                } = &workspace.graph.nodes()[&id]
                else {
                    return None;
                };
                let curve = serde_json::from_value::<Curve>(spec.clone()).ok()?;
                let mean = curve.at(x);
                if !mean.is_finite() || !scope_matches(&scope.condition, x) {
                    return Some((
                        id,
                        Prediction::Gaussian {
                            mean: 0.,
                            sigma: preset.sigma * 20.,
                        },
                    ));
                }
                Some((id, Prediction::Point(crate::core::ir::Value::Float(mean))))
            })
            .collect::<BTreeMap<_, _>>();
        if !predictions.is_empty() && predictions.len() == beliefs.log_posteriors.len() {
            candidates.push((
                index,
                Question {
                    prompt: format!(
                        "Measure {} at {} {x} (demo experiment {index})",
                        preset.y, preset.x
                    ),
                    cost: 1.0,
                    kind: QuestionKind::Quantitative {
                        noise: NoiseModel::Gaussian {
                            sigma: preset.sigma,
                        },
                        predictions,
                    },
                },
            ));
        }
    }
    Ok(candidates)
}

pub(super) fn rank(workspace: &Workspace, questions: &[Question]) -> Result<Vec<NextQuestion>> {
    let beliefs = beliefs(&workspace.graph)?;
    rank_with(workspace, &beliefs, questions)
}

fn rank_with(
    workspace: &Workspace,
    beliefs: &BeliefReport,
    questions: &[Question],
) -> Result<Vec<NextQuestion>> {
    Ok(rank_questions(&workspace.graph, beliefs, questions, 42)?
        .into_iter()
        .map(|rank| NextQuestion {
            question: questions[rank.index].clone(),
            experiment_id: None,
            rank,
        })
        .collect())
}

pub(super) fn top_experiment(workspace: &Workspace) -> Result<Option<usize>> {
    let beliefs = beliefs(&workspace.graph)?;
    let candidates = candidates(workspace, &beliefs)?;
    let questions = candidates
        .iter()
        .map(|(_, question)| question.clone())
        .collect::<Vec<_>>();
    Ok(rank_with(workspace, &beliefs, &questions)?
        .first()
        .map(|top| candidates[top.rank.index].0))
}

pub(super) fn experiment_ops(workspace: &Workspace, index: usize) -> Result<Vec<WorkspaceOp>> {
    let name = workspace
        .info
        .request
        .preset
        .as_deref()
        .context("no experiment oracle configured")?;
    let preset = preset(name)?;
    ensure!(index >= 3, "initial evidence is already available");
    let point = *preset.data.get(index).context("unknown experiment index")?;
    let evidence = measurement(name, point, preset.sigma)?;
    let mut graph = (*workspace.graph).clone();
    graph.add_node(evidence.clone())?;
    Ok(vec![
        WorkspaceOp::RecordEvidence {
            evidence,
            link: None,
        },
        WorkspaceOp::AttachVisual {
            visual: measurement_chart(&graph, &preset).context("missing measurement chart")?,
        },
    ])
}

pub(super) fn scope_split(workspace: &Workspace, condition: &str) -> Result<Vec<WorkspaceOp>> {
    let beliefs = beliefs(&workspace.graph)?;
    let hypotheses = workspace
        .graph
        .nodes()
        .iter()
        .filter(|(_, node)| matches!(node, NodeKind::Hypothesis { .. }))
        .filter(|(id, _)| {
            !workspace
                .graph
                .outgoing(**id)
                .any(|edge| matches!(edge.kind, EdgeKind::SplitsScope { .. }))
        });
    let (&hypothesis_id, node) = hypotheses
        .max_by(|(a, _), (b, _)| {
            beliefs.nodes[a]
                .probability
                .total_cmp(&beliefs.nodes[b].probability)
        })
        .context("no hypothesis to split")?;
    let mut witnesses = beliefs.anomalies.into_iter().collect::<Vec<_>>();
    if witnesses.is_empty() {
        witnesses.extend(
            workspace
                .graph
                .nodes()
                .iter()
                .filter_map(|(&id, node)| {
                    matches!(node, NodeKind::Evidence { outcome, .. } if outcome.is_scientific())
                        .then_some(id)
                })
                .take(8),
        );
    }
    ensure!(
        !witnesses.is_empty(),
        "scope split requires existing scientific observations"
    );
    let branches = [node.clone(), node.clone()];
    let mut ops = vec![WorkspaceOp::SplitScope {
        hypothesis_id,
        condition: condition.into(),
        branches,
        counterexample_ids: witnesses,
    }];
    if let Some(name) = workspace.info.request.preset.as_deref()
        && let Some(mut visual) = measurement_chart(&workspace.graph, &preset(name)?)
        && scope_test(condition, 0.).is_some()
    {
        let points = visual.series[0]["points"]
            .as_array()
            .context("chart points unavailable")?;
        let (in_scope, out_of_scope): (Vec<_>, Vec<_>) = points.iter().partition(|point| {
            point["x"]
                .as_f64()
                .and_then(|x| scope_test(condition, x))
                .unwrap_or(false)
        });
        visual.title = format!("{} grouped by {}", visual.title, condition);
        visual.series = vec![
            json!({"label":condition,"points":in_scope}),
            json!({"label":format!("Outside {condition}"),"points":out_of_scope}),
        ];
        ops.push(WorkspaceOp::AttachVisual { visual });
    }
    Ok(ops)
}

pub(super) fn view(
    workspace: &Workspace,
    zoom: usize,
    expanded: &BTreeSet<NodeId>,
) -> Result<WorkspaceView> {
    let graph = &workspace.graph;
    let mut beliefs = beliefs(graph)?;
    // Tutorial claims are independent propositions, not mutually exclusive models.
    for c in &workspace.project.claims {
        if let Some((&id,_))=graph.nodes().iter().find(|(_,n)|matches!(n,NodeKind::Hypothesis{grounder:GrounderSpec::FormalCheck(name),..} if name==&c.id))
            && let Some(b)=beliefs.nodes.get_mut(&id){
            use eidos_infer::belief::{EpistemicStatus,entropy};
            b.probability=c.posterior;b.entropy=entropy(c.posterior);
            b.status=match c.state.as_str(){"refuted"=>EpistemicStatus::Falsified,"established"=>EpistemicStatus::Verified,_=>EpistemicStatus::Underdetermined};
        }
    }
    let experiments = candidates(workspace, &beliefs)?;
    let mut questions = experiments
        .iter()
        .map(|(_, question)| question.clone())
        .collect::<Vec<_>>();
    let mut hypotheses = Vec::new();
    let mut literature = Vec::new();
    let mut certificates = Vec::new();
    let mut scientific = 0;
    for (&id, node) in graph.nodes() {
        match node {
            NodeKind::Hypothesis { statement, .. } => {
                hypotheses.push((beliefs.nodes[&id].probability, statement))
            }
            NodeKind::Literature { .. } => literature.push(node.clone()),
            NodeKind::Concept {
                abstraction_certificate: Some(cert),
                ..
            } => certificates.push(*cert),
            NodeKind::Evidence { outcome, .. } if outcome.is_scientific() => scientific += 1,
            _ => {}
        }
    }
    hypotheses.sort_by(|a, b| b.0.total_cmp(&a.0));
    if questions.is_empty() && literature.is_empty() && workspace.project.claims.is_empty() {
        questions.extend(
            graph
                .nodes()
                .iter()
                .filter(|(_, node)| matches!(node, NodeKind::Hypothesis { .. }))
                .take(32)
                .map(|(&target, _)| Question {
                    prompt: format!(
                        "Look for published evidence related to {}",
                        workspace.info.request.domain
                    ),
                    cost: 2.,
                    kind: QuestionKind::Literature { target },
                }),
        );
    }
    let mut summary_findings = vec![format!(
        "This workspace has {scientific} scientific observations and {} candidate explanations.",
        hypotheses.len()
    )];
    if let Some((probability, statement)) = hypotheses.first() {
        summary_findings.push(format!(
            "The highest-ranked explanation is ‘{statement}’, with {:.1}% of current belief.",
            probability * 100.0
        ));
    }
    if workspace.project.origin == ProjectOrigin::Tutorial {
        summary_findings.push("The preset uses simulated demonstration observations.".into());
    }
    summary_findings.push(format!(
        "The model leaves {:.1}% probability for explanations outside the current graph.",
        beliefs.open_world_mass * 100.
    ));
    if !workspace.project.claims.is_empty() {
        summary_findings = workspace
            .project
            .claims
            .iter()
            .map(|c| format!("{} ({}) {}", c.title, c.state, c.posterior))
            .collect();
    }
    let entropy = beliefs
        .log_posteriors
        .values()
        .copied()
        .chain([beliefs.open_world_mass.ln()])
        .filter(|value| value.is_finite())
        .map(|log_p| -log_p.exp() * log_p / std::f64::consts::LN_2)
        .sum();
    let math_audit = MathAudit {
        collapsed: true,
        chain_head: workspace
            .events
            .last()
            .context("missing workspace event")?
            .chain_head,
        open_world_mass: beliefs.open_world_mass,
        entropy,
        certificates,
    };
    Ok(WorkspaceView {
        workspace: workspace.info.clone(),
        origin: workspace.project.origin,
        claims: workspace.project.claims.clone(),
        playbook: workspace.project.playbook.clone(),
        branches: workspace.project.branches.clone(),
        protocol: workspace.project.protocol.clone(),
        stream: workspace
            .project
            .stream
            .iter()
            .map(|item| (**item).clone())
            .collect(),
        lab_state: workspace.project.lab_state.clone(),
        compiled_playbook_prompt: workspace.project.prompt(&workspace.info),
        graph: serde_json::to_value(graph.project_view(zoom, expanded))?,
        summary_findings,
        next_questions: rank_with(workspace, &beliefs, &questions)?
            .into_iter()
            .take(5)
            .map(|mut next| {
                next.experiment_id = experiments.get(next.rank.index).map(|(id, _)| *id);
                next
            })
            .collect(),
        abstraction_signal: AbstractionAdvisor::evaluate(graph, &beliefs),
        visuals: (*workspace.visuals).clone(),
        literature,
        recent_events: workspace.events.iter().rev().take(20).cloned().collect(),
        math_audit,
        beliefs,
    })
}
