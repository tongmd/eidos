use eidos_graph::*;
use serde_json::json;
use std::collections::BTreeSet;

fn hypothesis(statement: &str) -> NodeKind {
    NodeKind::Hypothesis {
        statement: statement.into(),
        scope: ScopeSpec {
            condition: "true".into(),
        },
        grounder: GrounderSpec::Qualitative("testable".into()),
    }
}

fn concept() -> ConceptSpec {
    ConceptSpec {
        intuition: "Two regimes share a mechanism".into(),
        holds_when: "steady state".into(),
        breaks_when: Some("during transients".into()),
    }
}

fn evidence(outcome: EvidenceOutcome) -> NodeKind {
    NodeKind::Evidence {
        trial_id: ContentHash::digest(b"trial"),
        artifact_hash: ContentHash::digest(b"artifact"),
        outcome,
        summary: "Outcome".into(),
    }
}

#[test]
fn canonical_identity_and_dag_validation() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let first = graph.add_node(NodeKind::Observable {
        schema: json!({"x": -0.0, "b": 2}),
        unit: None,
    })?;
    let other = graph.add_node(NodeKind::Observable {
        schema: json!({"b": 2, "x": 0.0}),
        unit: None,
    })?;
    assert_eq!(first, other);
    let second = graph.add_node(hypothesis("second"))?;
    let proposed = EdgeKind::DependsOn {
        grounding: EdgeGrounding::Proposed,
    };
    let dependency = graph.add_edge(first, second, proposed.clone())?;
    assert_ne!(first.0, dependency.0);
    assert!(graph.add_edge(second, first, proposed.clone()).is_err());
    assert!(
        graph
            .add_edge(second, NodeId(ContentHash::digest(b"missing")), proposed)
            .is_err()
    );
    assert!(
        graph
            .add_edge(
                second,
                first,
                EdgeKind::Abstracts {
                    fidelity_score: 0.0,
                    complexity_saved: 1.0
                }
            )
            .is_err()
    );
    assert_eq!(graph.edges().len(), 1);
    Ok(())
}

#[test]
fn surgery_is_atomic_reversible_and_preserves_zoom_lineage() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let parent = graph.add_node(hypothesis("constant slope"))?;
    let witness = graph.add_node(evidence(EvidenceOutcome::Measurement { value: json!(5) }))?;
    let dependency = graph.add_edge(
        parent,
        witness,
        EdgeKind::Causal {
            strength: None,
            grounding: EdgeGrounding::Proposed,
        },
    )?;
    let initial = graph.clone();
    let split = graph.split_scope(
        parent,
        "x > 0",
        hypothesis("positive slope"),
        hypothesis("negative slope"),
        &[witness],
    )?;
    let [positive, negative] = split.result;
    for (id, predicate) in [
        (positive, "(true) and (x > 0)"),
        (negative, "(true) and not (x > 0)"),
    ] {
        assert!(
            matches!(&graph.nodes()[&id], NodeKind::Hypothesis { scope, .. } if scope.condition == predicate)
        );
    }
    let mut certificate = AbstractionCertificate {
        fidelity_delta_ll: -1.0,
        complexity_before: 5.0,
        complexity_after: 3.0,
        max_ll_drop: 0.1,
    };
    assert!(
        graph
            .coarsen(&split.result, concept(), certificate)
            .is_err()
    );
    assert_eq!(graph.nodes().len(), 4);
    certificate.fidelity_delta_ll = -0.05;
    let compact = graph.coarsen(&split.result, concept(), certificate)?;
    let collapsed = graph.project_view(0, &BTreeSet::new());
    assert!(!collapsed.nodes.contains_key(&positive));
    assert!(
        collapsed
            .edges
            .iter()
            .all(|edge| collapsed.nodes.contains_key(&edge.source)
                && collapsed.nodes.contains_key(&edge.target))
    );
    assert!(serde_json::to_value(&collapsed).is_ok());
    assert!(
        graph
            .project_view(0, &BTreeSet::from([compact.result]))
            .nodes
            .contains_key(&negative)
    );
    assert_eq!(
        graph.project_view(1, &BTreeSet::new()).nodes.len(),
        graph.nodes().len()
    );
    let latent = graph.invent_latent(&[witness], concept(), &[dependency])?;
    assert!(!initial.nodes().contains_key(&latent.result));
    assert!(graph.edges().contains_key(&dependency));
    assert!(
        graph
            .incoming(latent.result)
            .any(|edge| edge.source == witness)
    );
    graph.undo(latent.undo)?;
    graph.undo(compact.undo)?;
    graph.undo(split.undo)?;
    assert_eq!(graph.nodes(), initial.nodes());
    assert_eq!(graph.edges(), initial.edges());
    assert_eq!(graph.outgoing(parent).count(), 1);
    let before = graph.nodes().len();
    assert!(
        graph
            .record_evidence(
                evidence(EvidenceOutcome::FormalResult { holds: true }),
                Some((
                    positive,
                    EvidenceLink::Supports {
                        log_likelihood: None,
                        weight: 1.0
                    }
                ))
            )
            .is_err()
    );
    assert_eq!(before, graph.nodes().len());
    Ok(())
}

#[test]
fn visualization_requires_real_scientific_evidence() -> anyhow::Result<()> {
    let mut graph = EpistemicGraph::default();
    let failed = graph.add_node(evidence(EvidenceOutcome::InfraError {
        message: "timeout".into(),
    }))?;
    let good = graph.add_node(evidence(EvidenceOutcome::Measurement { value: json!(1) }))?;
    let mut viz = DynamicVizSpec {
        chart_type: ChartType::CurveFit,
        title: "Fit".into(),
        x_label: "x".into(),
        y_label: "y".into(),
        series: vec![],
        evidence_ids: vec![good],
    };
    viz.verify_viz_grounded(&graph)?;
    viz.evidence_ids.push(failed);
    assert!(viz.verify_viz_grounded(&graph).is_err());
    viz.evidence_ids[1] = NodeId(ContentHash::digest(b"missing"));
    assert!(viz.verify_viz_grounded(&graph).is_err());
    Ok(())
}
