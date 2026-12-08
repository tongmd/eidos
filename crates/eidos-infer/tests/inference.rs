use eidos_graph::*;
use eidos_infer::{
    NoiseModel, Prediction, Value, abstraction::*, belief::*, curiosity::*, parametric::*,
};
use serde_json::json;
use std::collections::BTreeMap;

fn model(
    graph: &mut EpistemicGraph,
    statement: &str,
    behavior: &[u8],
) -> anyhow::Result<HypothesisModel> {
    let id = graph.add_node(NodeKind::Hypothesis {
        statement: statement.into(),
        scope: ScopeSpec {
            condition: "true".into(),
        },
        grounder: GrounderSpec::ParametricModel(json!({"model":"linear"})),
    })?;
    Ok(HypothesisModel {
        id,
        behavior: behavior.to_vec(),
        code_bits: 30.0,
    })
}

fn evidence(outcome: EvidenceOutcome, trial: u8) -> NodeKind {
    NodeKind::Evidence {
        trial_id: ContentHash::digest(&[trial]),
        artifact_hash: ContentHash::digest(&[trial, 1]),
        outcome,
        summary: format!("Trial {trial}"),
    }
}

fn observed(graph: &mut EpistemicGraph, value: f64, trial: u8) -> anyhow::Result<NodeId> {
    graph.add_node(evidence(
        EvidenceOutcome::Measurement {
            value: json!(value),
        },
        trial,
    ))
}

#[test]
fn escape_mass_rises_when_all_predictors_miss_and_aliases_cannot_dilute_it() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let models = [
        model(&mut graph, "constant zero", b"zero")?,
        model(&mut graph, "constant one", b"one")?,
    ];
    let noise = NoiseModel::Gaussian { sigma: 1.0 };
    let mut predictions = BTreeMap::from([
        (models[0].id, Prediction::Point(Value::Float(0.0))),
        (models[1].id, Prediction::Point(Value::Float(1.0))),
    ]);
    let mut prior = infer(&graph, &models, &[])?.open_world_mass;
    let mut history = vec![];
    let mut updates = vec![];
    for trial in 0..4 {
        let id = observed(&mut graph, 4.0 + 0.25 * f64::from(trial), trial)?;
        updates.push(LikelihoodUpdate::from_predictions_with_history(
            &graph,
            id,
            &noise,
            &predictions,
            &history,
        )?);
        history.push(id);
        let beliefs = infer(&graph, &models, &updates)?;
        assert!(beliefs.open_world_mass > prior);
        prior = beliefs.open_world_mass;
    }
    let beliefs = infer(&graph, &models, &updates)?;
    assert!(beliefs.open_world_mass > 0.35);
    assert_eq!(
        AbstractionAdvisor::evaluate(&graph, &beliefs),
        AbstractionSignal::Needed(AbstractionReason::ExplanatoryBreakdown)
    );
    let mut augmented = models.to_vec();
    for index in 0..15 {
        let alias = model(&mut graph, &format!("zero alias {index}"), b"zero")?;
        predictions.insert(alias.id, predictions[&models[0].id].clone());
        for update in &mut updates {
            update
                .model_log_likelihoods
                .insert(alias.id, update.model_log_likelihoods[&models[0].id]);
        }
        augmented.push(alias);
    }
    let augmented = infer(&graph, &augmented, &updates)?;
    assert_eq!(augmented.open_world_mass, beliefs.open_world_mass);
    assert_eq!(augmented.log_posteriors.len(), 2);
    Ok(())
}

#[test]
fn failure_outcomes_cannot_change_scientific_posteriors_or_structure() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let models = [model(&mut graph, "stable", b"stable")?];
    let measurable = observed(&mut graph, 1.0, 0)?;
    let update = LikelihoodUpdate {
        evidence_id: measurable,
        model_log_likelihoods: BTreeMap::from([(models[0].id, -1.0)]),
        baseline_log_likelihood: -3.0,
    };
    let original = infer(&graph, &models, std::slice::from_ref(&update))?;
    let mut updates = vec![update];
    for (trial, outcome) in [
        (
            1,
            EvidenceOutcome::InfraError {
                message: "HTTP 429".into(),
            },
        ),
        (
            2,
            EvidenceOutcome::EstimatorCollapse {
                message: "low ESS".into(),
            },
        ),
    ] {
        let failed = graph
            .record_evidence(
                evidence(outcome, trial),
                Some((
                    models[0].id,
                    EvidenceLink::Refutes {
                        residual: Some(100.0),
                        hard_falsification: true,
                    },
                )),
            )?
            .result;
        assert!(
            graph
                .add_edge(
                    failed,
                    models[0].id,
                    EdgeKind::Refutes {
                        residual: None,
                        hard_falsification: true,
                        witness: ContentHash::digest(&[trial, 1])
                    }
                )
                .is_err()
        );
        assert!(
            graph
                .add_edge(
                    measurable,
                    models[0].id,
                    EdgeKind::DependsOn {
                        grounding: EdgeGrounding::Executable(failed)
                    }
                )
                .is_err()
        );
        updates.push(LikelihoodUpdate {
            evidence_id: failed,
            model_log_likelihoods: BTreeMap::from([(models[0].id, f64::NEG_INFINITY)]),
            baseline_log_likelihood: f64::NAN,
        });
    }
    assert!(graph.edges().is_empty());
    assert_eq!(infer(&graph, &models, &updates)?, original);
    Ok(())
}

#[test]
fn clean_linear_model_needs_no_abstraction_until_graph_becomes_dense() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let models = [model(&mut graph, "direct linear fit", b"linear")?];
    let measured = observed(&mut graph, 4.0, 0)?;
    let update = LikelihoodUpdate::from_predictions(
        &graph,
        measured,
        &NoiseModel::Gaussian { sigma: 0.1 },
        &BTreeMap::from([(models[0].id, Prediction::Point(Value::Float(4.0)))]),
    )?;
    let updates = [update];
    let beliefs = infer(&graph, &models, &updates)?;
    assert_eq!(
        AbstractionAdvisor::evaluate(&graph, &beliefs),
        AbstractionSignal::NotNeeded
    );
    let mut features = vec![models[0].id];
    for index in 0..5 {
        features.push(graph.add_node(NodeKind::Observable {
            schema: json!({"feature": index}),
            unit: None,
        })?);
    }
    for (index, &source) in features.iter().enumerate() {
        for &target in &features[index + 1..] {
            graph.add_edge(
                source,
                target,
                EdgeKind::DependsOn {
                    grounding: EdgeGrounding::Statistical(measured),
                },
            )?;
        }
    }
    let beliefs = infer(&graph, &models, &updates)?;
    assert_eq!(
        AbstractionAdvisor::evaluate(&graph, &beliefs),
        AbstractionSignal::Needed(AbstractionReason::ComprehensionBottleneck)
    );
    let certificate = CausalAbstractionVerifier::certify(-10.0, -10.125, 30.0, 12.0, 0.125);
    graph.coarsen(
        &features,
        ConceptSpec {
            intuition: "Shared linear response".into(),
            holds_when: "stable input".into(),
            breaks_when: None,
        },
        certificate,
    )?;
    assert_eq!(
        AbstractionAdvisor::evaluate(&graph, &infer(&graph, &models, &updates)?),
        AbstractionSignal::NotNeeded
    );
    Ok(())
}

#[test]
fn structural_and_parallel_eig_ranking_are_replayable() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let models = [
        model(&mut graph, "weak response", b"weak")?,
        model(&mut graph, "strong response", b"strong")?,
    ];
    let observation = graph.add_node(NodeKind::Observable {
        schema: json!("response"),
        unit: None,
    })?;
    graph.add_edge(
        models[0].id,
        observation,
        EdgeKind::DependsOn {
            grounding: EdgeGrounding::Proposed,
        },
    )?;
    graph.add_edge(
        models[0].id,
        models[1].id,
        EdgeKind::CompetesWith {
            divergence_query: None,
            rationale: "Different slopes".into(),
        },
    )?;
    let beliefs = infer(&graph, &models, &[])?;
    let experiment = |cost| Question {
        prompt: "Measure at the high setting".into(),
        cost,
        kind: QuestionKind::Quantitative {
            noise: NoiseModel::Gaussian { sigma: 0.5 },
            predictions: BTreeMap::from([
                (models[0].id, Prediction::Point(Value::Float(1.0))),
                (models[1].id, Prediction::Point(Value::Float(5.0))),
            ]),
        },
    };
    let questions = [
        experiment(1.0),
        experiment(2.0),
        Question {
            prompt: "Check prior work".into(),
            cost: 1.0,
            kind: QuestionKind::Literature {
                target: models[0].id,
            },
        },
    ];
    let calculate = |threads| -> anyhow::Result<_> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?
            .install(|| rank_questions(&graph, &beliefs, &questions, 42))
    };
    let ranked = calculate(1)?;
    assert_eq!(ranked, calculate(4)?);
    assert_eq!(
        ranked.iter().map(|item| item.index).collect::<Vec<_>>(),
        [2, 0, 1]
    );
    assert_eq!(
        ranked[0].score,
        2.0 * beliefs.nodes[&models[0].id].entropy + 0.5
    );
    assert_eq!(ranked[1].score, 2.0 * ranked[2].score);
    assert!(ranked[1].why_it_matters.contains("different outcomes"));
    Ok(())
}

#[test]
fn conjugate_and_importance_updates_match_reference_values() -> anyhow::Result<()> {
    let (beta, score) = BetaBernoulli {
        alpha: 1.0,
        beta: 1.0,
    }
    .update(&[true, false, true])?;
    assert_eq!(
        beta,
        BetaBernoulli {
            alpha: 3.0,
            beta: 2.0
        }
    );
    assert!((score - (1.0_f64 / 12.0).ln()).abs() < 1e-12);
    let (nig, score) = NormalInverseGamma {
        mean: 0.0,
        precision: 1.0,
        shape: 2.0,
        scale: 2.0,
    }
    .update(&[2.0])?;
    assert_eq!(
        nig,
        NormalInverseGamma {
            mean: 1.0,
            precision: 2.0,
            shape: 2.5,
            scale: 3.0
        }
    );
    let reference = libm::lgamma(2.5) - libm::lgamma(2.0) + 2.0 * 2.0_f64.ln()
        - 2.5 * 3.0_f64.ln()
        - 0.5 * (2.0 * std::f64::consts::TAU).ln();
    assert!((score - reference).abs() < 1e-12);
    let priors = [GaussianPrior {
        mean: 0.0,
        sigma: 1.0,
    }];
    let observations = [GaussianObservation {
        inputs: vec![1.0],
        outcome: 1.0,
    }];
    let settings = ImportanceConfig {
        particles: 4096,
        min_ess: 50.0,
        seed: 19,
    };
    let result = gaussian_linear(&priors, &observations, 1.0, settings)?;
    assert_eq!(
        result,
        gaussian_linear(&priors, &observations, 1.0, settings)?
    );
    let ImportanceOutcome::Updated(posterior) = result else {
        panic!("unexpected collapse")
    };
    let Prediction::Gaussian { mean, sigma } =
        posterior.predict(&[1.0], |parameters, inputs| parameters[0] * inputs[0])?
    else {
        panic!("expected Gaussian")
    };
    assert!((mean - 0.5).abs() < 0.05 && (sigma - 0.5_f64.sqrt()).abs() < 0.05);
    assert!(matches!(
        gaussian_parametric(&priors, &observations, 0.00001, settings, |params, _| {
            params[0].powi(2)
        })?,
        ImportanceOutcome::EstimatorCollapse { .. }
    ));
    Ok(())
}

#[test]
fn grounded_factors_propagate_confirmation_and_contradiction() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let source = model(&mut graph, "mechanism", b"mechanism")?.id;
    let downstream = model(&mut graph, "effect", b"effect")?.id;
    let support = graph
        .record_evidence(
            evidence(EvidenceOutcome::FormalResult { holds: true }, 1),
            Some((
                source,
                EvidenceLink::Supports {
                    log_likelihood: None,
                    weight: 6.0,
                },
            )),
        )?
        .result;
    graph.add_edge(
        source,
        downstream,
        EdgeKind::Causal {
            strength: Some(0.95),
            grounding: EdgeGrounding::Formal(support),
        },
    )?;
    let confirmed = infer(&graph, &[], &[])?;
    assert_eq!(confirmed.nodes[&source].status, EpistemicStatus::Verified);
    assert_eq!(
        confirmed.nodes[&downstream].status,
        EpistemicStatus::Leading
    );
    assert!(confirmed.nodes[&downstream].entropy < 0.5);
    graph.record_evidence(
        evidence(EvidenceOutcome::FormalResult { holds: false }, 2),
        Some((
            source,
            EvidenceLink::Refutes {
                residual: None,
                hard_falsification: true,
            },
        )),
    )?;
    let contradicted = infer(&graph, &[], &[])?;
    assert_eq!(
        contradicted.nodes[&source].status,
        EpistemicStatus::Falsified
    );
    assert!(contradicted.nodes[&downstream].probability < 0.1);
    Ok(())
}
