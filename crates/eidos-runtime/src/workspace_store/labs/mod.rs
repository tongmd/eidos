mod cube;
mod fixtures;
use super::{
    store::{Record, Workspace},
    *,
};
use anyhow::Context;
use serde_json::json;

fn suite(name: &str) -> Option<Value> {
    let (upstream, adapter, metric) = match name {
        "newtonbench" => (
            "HKUST-KnowComp/NewtonBench",
            Some("adapters/newtonbench_eval.py"),
            "held-out law evaluation",
        ),
        "boxinggym" => (
            "kanishkg/boxing-gym",
            Some("adapters/boxinggym_oracle.py"),
            "unseen question prediction",
        ),
        "mlgym" => (
            "facebookresearch/MLGym",
            Some("adapters/mlgym_autoresearch_eval.py"),
            "upstream task scorer",
        ),
        "cayleypy" => ("cayleypy/cayleypy", None, "expanded path length"),
        _ => return None,
    };
    Some(
        json!({"suite":name,"upstream":format!("https://github.com/{upstream}"),"adapter":adapter,"metric":metric,"status":"unconfigured","revision":null}),
    )
}
pub(super) fn special(name: &str) -> bool {
    matches!(
        name,
        "cube-commutator" | "validation-leakage" | "zero-double-spend"
    ) || suite(name).is_some()
}
pub(super) fn configure(r: &mut CreateWorkspaceReq) -> Result<bool> {
    let preset = r.preset.as_deref().unwrap_or("");
    let origin = if suite(preset).is_some() {
        ProjectOrigin::ExternalSuite
    } else if r.preset.is_some() {
        ProjectOrigin::Tutorial
    } else {
        r.origin.unwrap_or(ProjectOrigin::ResearchRepository)
    };
    ensure!(
        r.origin.is_none_or(|o| o == origin),
        "origin conflicts with preset"
    );
    ensure!(
        !r.blind_mode || preset == "cube-commutator",
        "blind mode requires cube"
    );
    r.origin = Some(origin);
    Ok(special(preset))
}
fn node(c: &ClaimItem) -> NodeKind {
    NodeKind::Hypothesis {
        statement: c.statement.clone(),
        scope: ScopeSpec {
            condition: c.scope.clone(),
        },
        grounder: GrounderSpec::FormalCheck(c.id.clone()),
    }
}
pub(super) fn initialize(w: &mut Workspace) -> Result<()> {
    let preset = w.info.request.preset.as_deref().unwrap_or("");
    let p = &mut w.project;
    let mut add = |id: &str, title: &str, statement: &str, q: &str, prior: f64| -> Result<()> {
        let claim = ClaimItem {
            id: id.into(),
            title: title.into(),
            statement: statement.into(),
            quantifier: q.into(),
            prior,
            posterior: prior,
            state: "open".into(),
            scope: preset.into(),
            counterexample: None,
            certificate_summary: None,
            trial_count: 0,
        };
        Arc::make_mut(&mut w.graph).add_node(node(&claim))?;
        p.claims.push(claim);
        Ok(())
    };
    match preset {
        "cube-commutator" => {
            add(
                "c_ru_f2l",
                "Two-face preservation",
                "[R,U] preserves all first-two-layer cubies.",
                "for_all",
                0.55,
            )?;
            add(
                "c_rurd_cycle",
                "Three-corner cycle",
                "A setup conjugate of [R U R',D] cycles three upper corners and fixes the other 17 pieces.",
                "exists",
                0.35,
            )?;
            set_blind(p, &w.info)?;
        }
        "validation-leakage" => {
            add(
                "c_random_cv",
                "Random split",
                "Row-wise splitting isolates buildings.",
                "for_all",
                0.55,
            )?;
            add(
                "c_group_oof",
                "Group isolation",
                "Each held-out building is absent from the training fold.",
                "for_all",
                0.5,
            )?;
            add(
                "c_group_oof_gain",
                "Generalization",
                "Neighborhood encoding improves grouped validation R².",
                "expected_effect",
                0.5,
            )?;
            p.lab_state =
                Some(json!({"buildings":(101..=120).collect::<Vec<_>>(),"heldout_building":117}));
        }
        "zero-double-spend" => {
            add(
                "c_naive",
                "Read then debit",
                "Reading before a separate debit is safe across the bounded schedules.",
                "for_all",
                0.55,
            )?;
            add(
                "c_receipt",
                "Atomic receipts",
                "Atomic debit and receipt preserve all bounded schedule invariants.",
                "for_all",
                0.5,
            )?;
            p.lab_state = Some(json!({"clients":2,"schedules":24}));
        }
        _ => p.lab_state = suite(preset),
    }
    Ok(())
}
pub(super) fn set_blind(p: &mut Project, info: &WorkspaceInfo) -> Result<()> {
    p.lab_state = Some(cube::initial(
        info,
        p.lab_state
            .as_ref()
            .is_some_and(|v| v["solved_cubies"] == 20),
    ));
    if let Some(s) = p.playbook.first_mut() {
        s.implementation = cube::implementation(info);
    }
    Ok(())
}
type Verdict = (String, f64, Option<Value>, Option<String>);
#[derive(Serialize, Deserialize, Clone)]
pub(in crate::workspace_store) struct Outcome {
    trial: String,
    card: Value,
    state: Option<Value>,
    verdicts: Vec<Verdict>,
    strategy: Option<StrategyItem>,
    invoke: Option<String>,
    free: bool,
}
impl Outcome {
    fn new(trial: &str) -> Self {
        Self {
            trial: trial.into(),
            card: json!({}),
            state: None,
            verdicts: vec![],
            strategy: None,
            invoke: None,
            free: false,
        }
    }
    fn refute(&mut self, id: &str, witness: Value) {
        self.verdicts.push((id.into(), 0., Some(witness), None));
    }
    fn establish(&mut self, id: &str, summary: &str) {
        self.verdicts
            .push((id.into(), 1., None, Some(summary.into())));
    }
    #[allow(clippy::too_many_arguments)]
    fn promote(
        &mut self,
        id: &str,
        signature: &str,
        effect: &str,
        pre: &str,
        preserve: &str,
        implementation: &str,
        n: usize,
    ) {
        // Fixed 4-bit codes in this small tutorial action dictionary, per invocation.
        self.strategy = Some(StrategyItem {
            id: id.into(),
            handle: format!("{id}{signature}"),
            tier: "certified_operator".into(),
            summary: effect.into(),
            preconditions: vec![pre.into()],
            effects: vec![effect.into()],
            preserves: vec![preserve.into()],
            implementation: implementation.into(),
            raw_steps: n,
            compressed_steps: 1,
            mdl_gain_bits: 4. * (n - 1) as f64,
            invocations: 0,
            status: "active".into(),
        });
    }
}
pub(super) fn admit(w: &mut Workspace, out: &Outcome, seq: u64, at: u64) -> Result<Value> {
    let p = &mut w.project;
    let mut card = out.card.clone();
    card["type"] = json!("trial");
    card["trial"] = json!(out.trial);
    card["cost_units"] = json!(u64::from(!out.free));
    let infra = out.trial == "simulate_infra_error";
    let mut members = vec![];
    for (id, posterior, witness, summary) in &out.verdicts {
        let c = p
            .claims
            .iter_mut()
            .find(|c| &c.id == id)
            .context("missing claim")?;
        c.trial_count += 1;
        c.counterexample = witness.clone();
        c.certificate_summary = summary.clone();
        c.posterior = *posterior;
        c.state = if witness.is_some() {
            "refuted"
        } else if summary.is_some() {
            "established"
        } else {
            "open"
        }
        .into();
        let graph = Arc::make_mut(&mut w.graph);
        let target = graph.add_node(node(c))?;
        let evidence = NodeKind::Evidence {
            trial_id: ContentHash::of(&(&w.info.id, seq, id))?,
            outcome: if c.state == "open" {
                EvidenceOutcome::Measurement {
                    value: card.clone(),
                }
            } else {
                EvidenceOutcome::FormalResult {
                    holds: c.state == "established",
                }
            },
            artifact_hash: ContentHash::of(&card)?,
            summary: c.statement.clone(),
        };
        let link = if witness.is_some() {
            EvidenceLink::Refutes {
                residual: None,
                hard_falsification: true,
            }
        } else {
            EvidenceLink::Supports {
                log_likelihood: None,
                weight: 1.,
            }
        };
        let evidence_id = graph
            .record_evidence(evidence, Some((target, link)))?
            .result;
        members.extend([target, evidence_id]);
    }
    if let Some(id) = &out.invoke {
        let s = p
            .playbook
            .iter_mut()
            .find(|s| s.id == *id && s.status == "active")
            .context("strategy unavailable")?;
        s.invocations += 1;
        card["strategy_id"] = json!(id);
    }
    if let Some(state) = &out.state {
        p.lab_state = Some(state.clone());
    }
    card["verdicts"] = json!(out.verdicts);
    let item = p.post(seq, at, "trial", &out.trial, card.clone());
    if infra {
        item.status = "infra_error".into();
    }
    if let Some(s) = &out.strategy
        && !p.playbook.iter().any(|a| a.id == s.id)
    {
        ensure!(
            s.mdl_gain_bits > 0. && out.verdicts.iter().any(|v| v.3.is_some()),
            "no certified compression"
        );
        Arc::make_mut(&mut w.graph).coarsen(
            &members,
            ConceptSpec {
                intuition: s.handle.clone(),
                holds_when: s.preconditions.join(", "),
                breaks_when: None,
            },
            AbstractionCertificate {
                fidelity_delta_ll: 0.,
                complexity_before: s.raw_steps as f64 * 4.,
                complexity_after: 4.,
                max_ll_drop: 0.,
            },
        )?;
        p.playbook.push(s.clone());
        p.post(
            seq,
            at,
            "strategy",
            &s.handle,
            json!({"type":"strategy","strategy":s}),
        );
    }
    Ok(card)
}
pub(super) fn verified(w: &Workspace, trial: &str, args: &Value) -> Result<Outcome> {
    Ok(if trial == "simulate_infra_error" {
        let mut out = Outcome::new(trial);
        out.free = true;
        out.card =
            json!({"infra_error":true,"error":"Simulated worker timeout","belief_changed":false});
        out
    } else {
        match w.info.request.preset.as_deref() {
            Some("cube-commutator") => cube::run(w, trial, args)?,
            Some("validation-leakage") => fixtures::validation(trial, args)?,
            Some("zero-double-spend") => fixtures::reservations(trial, args)?,
            _ => anyhow::bail!("unknown lab"),
        }
    })
}

impl WorkspaceEngine {
    pub async fn run_trial(
        &self,
        id: &str,
        trial: &str,
        args: Value,
        key: Option<String>,
    ) -> Result<Arc<GraphEvent>> {
        let w = self.workspace(id)?;
        ensure!(
            w.project.origin == ProjectOrigin::Tutorial,
            "no configured tutorial verifier"
        );
        let run_id = format!("lab/{}", key.unwrap_or_else(uuid));
        let request = ContentHash::of(&(trial, &args))?;
        if let Some((hash, reserved)) = w.receipts.get(&format!("reserve/{run_id}")) {
            if reserved.kind == "trial" {
                ensure!(*hash == ContentHash::of(&request)?, "idempotency conflict");
                return Ok(reserved.clone());
            }
            ensure!(
                *hash == ContentHash::of(&(None::<usize>, 1u64, request))?,
                "idempotency conflict"
            );
            if let Some((_, done)) = w.receipts.get(&format!("settle/{run_id}")) {
                return Ok(done.clone());
            }
        }
        let lab = verified(&w, trial, &args)?;
        if let Some(strategy) = &lab.invoke {
            ensure!(
                w.project
                    .playbook
                    .iter()
                    .any(|s| s.id == *strategy && s.status == "active"),
                "strategy must first be certified"
            );
        }
        if lab.free {
            return self
                .record(
                    id,
                    Record::FreeTrial {
                        run_id,
                        request,
                        at: now(),
                        lab,
                    },
                )
                .await;
        }
        let engine = self.clone();
        let id = id.to_owned();
        tokio::spawn(async move {
            let reserve = engine
                .record(
                    &id,
                    Record::Reserve {
                        verified: Some(lab.clone()),
                        run_id: run_id.clone(),
                        candidate: None,
                        cost_units: 1,
                        request,
                    },
                )
                .await?;
            engine
                .record(
                    &id,
                    Record::Settle {
                        run_id,
                        token: reserve.seq,
                        ops: vec![],
                        charge: true,
                        lab: Some(lab),
                        at: now(),
                    },
                )
                .await
        })
        .await?
    }
    pub async fn invoke_strategy(
        &self,
        id: &str,
        strategy: &str,
        args: Value,
        key: Option<String>,
    ) -> Result<Arc<GraphEvent>> {
        let w = self.workspace(id)?;
        ensure!(
            w.project
                .playbook
                .iter()
                .any(|s| s.status == "active" && (s.id == strategy || s.handle == strategy)),
            "unknown or inactive strategy"
        );
        self.run_trial(id, "invoke_strategy", args, key).await
    }
}
