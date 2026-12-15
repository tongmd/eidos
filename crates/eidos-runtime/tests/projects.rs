use anyhow::Result;
use eidos_runtime::{ledger::Ledger, workspace_store::*};
use serde_json::{Value, json};
fn request(preset: &str) -> CreateWorkspaceReq {
    CreateWorkspaceReq {
        title: "Test".into(),
        goal: "Verify".into(),
        domain: "test".into(),
        budget: 5,
        preset: (!preset.is_empty()).then(|| preset.to_owned()),
        ..Default::default()
    }
}
fn view(e: &WorkspaceEngine, id: &str) -> WorkspaceView {
    e.get_workspace_view(id, 0, &Default::default()).unwrap()
}
#[tokio::test]
async fn cube_certification_replay_and_recovery() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("db");
    let ledger = Ledger::open(&path)?;
    let e = WorkspaceEngine::open_shared(ledger.db())?;
    let id = &e.create_workspace(request("cube-commutator")).await?.id;
    let initial = view(&e, id).lab_state.unwrap();
    assert_eq!(initial["solved_cubies"], 17);
    assert_eq!(initial["f2l_solved"], 12);
    let ru = e
        .run_trial(id, "commutator_ru", Value::Null, Some("one".into()))
        .await?;
    assert!(ru.result["after"]["f2l_solved"].as_u64().unwrap() < 12);
    let replay = e
        .run_trial(id, "alias", json!({"moves":"R U R' U'"}), None)
        .await?;
    assert_eq!(replay.result["blocked"], true);
    let after = view(&e, id);
    assert_eq!(after.workspace.spent, 1);
    assert_eq!(after.claims[0].posterior, 0.);
    e.run_trial(id, "simulate_infra_error", Value::Null, None)
        .await?;
    assert_eq!(after.claims, view(&e, id).claims);
    e.run_trial(id, "commutator_rurd", Value::Null, None)
        .await?;
    let v = view(&e, id);
    assert_eq!(v.playbook.len(), 1);
    assert_eq!(v.claims[1].posterior, 1.);
    assert!(v.compiled_playbook_prompt.contains("cycle_three_corners"));
    let event = e
        .invoke_strategy(id, &v.playbook[0].handle, Value::Null, None)
        .await?;
    assert_eq!(
        event.result["core_trajectory"],
        json!([17, 11, 6, 12, 5, 2, 7, 12, 20])
    );
    assert_eq!(
        event.result["frames"].as_array().unwrap().last().unwrap()["solved_cubies"],
        20
    );
    for f in event.result["frames"].as_array().unwrap() {
        let colors = f["faces"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|face| face.as_array().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(colors.len(), 54);
        for i in 0..6 {
            assert_eq!(colors.iter().filter(|x| ***x == i).count(), 9);
        }
    }
    e.toggle_blind(id, Some(true)).await?;
    let blind = view(&e, id).lab_state.unwrap();
    assert_eq!(blind["generators"][0], "g1");
    assert_eq!(blind["state"].as_array().unwrap().len(), 48);
    let active = e.reserve_run(id, "lease", 2).await?;
    let mut stale = active.clone();
    stale.fencing_token += 1;
    assert!(e.settle_run(id, &stale, true).await.is_err());
    let mut watch = e.subscribe();
    drop(e);
    while watch.changed().await.is_ok() {}
    let e = WorkspaceEngine::open_shared(ledger.db())?;
    assert_eq!(
        e.run_trial(id, "commutator_ru", Value::Null, Some("one".into()))
            .await?,
        ru
    );
    assert!(
        e.run_trial(id, "commutator_rurd", Value::Null, Some("one".into()))
            .await
            .is_err()
    );
    assert_eq!(view(&e, id).workspace.reserved, 2);
    let a = e.settle_run(id, &active, true).await?;
    assert_eq!(a, e.settle_run(id, &active, true).await?);
    assert_eq!(view(&e, id).workspace.spent, 5);
    Ok(())
}
#[tokio::test]
async fn grouped_validation_and_schedules() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let e = WorkspaceEngine::open(tmp.path().join("db"))?;
    let id = &e.create_workspace(request("validation-leakage")).await?.id;
    let r = e
        .run_trial(id, "random_cv_split", Value::Null, None)
        .await?;
    assert!(r.result["random_cv_r2"].as_f64().unwrap() > 0.98);
    assert!(r.result["heldout_building_117_r2"].as_f64().unwrap() <= 0.05);
    e.run_trial(id, "group_oof_cv", Value::Null, None).await?;
    let v = view(&e, id);
    assert_eq!(v.claims[2].posterior, 0.97);
    assert_eq!(v.claims[1].posterior, 1.);
    let r = e
        .invoke_strategy(id, "group_oof_transform", json!({"folds":4}), None)
        .await?;
    assert_eq!(r.result["folds"], 4);
    let id = &e.create_workspace(request("zero-double-spend")).await?.id;
    let r = e
        .run_trial(id, "naive_interleaving", Value::Null, None)
        .await?;
    assert_eq!(r.result["counterexample"]["schedule"], 7);
    let r = e
        .run_trial(id, "cas_receipt_exhaust", Value::Null, None)
        .await?;
    assert_eq!(r.result["passed"], 24);
    assert_eq!(view(&e, id).playbook[0].id, "reserve_once");
    for name in ["mlgym", "newtonbench", "boxinggym", "cayleypy"] {
        let id = &e.create_workspace(request(name)).await?.id;
        assert_eq!(view(&e, id).origin, ProjectOrigin::ExternalSuite);
        assert!(
            e.run_trial(id, "commutator_ru", Value::Null, None)
                .await
                .is_err()
        );
    }
    Ok(())
}
#[tokio::test]
async fn protocol_and_file_boundaries() -> Result<()> {
    use std::fs;
    let tmp = tempfile::tempdir()?;
    let e = WorkspaceEngine::open(tmp.path().join("db"))?;
    let root = tmp.path().join("repo");
    fs::create_dir(&root)?;
    fs::write(root.join("Cargo.toml"), "")?;
    fs::write(root.join("input"), "x".repeat(65537))?;
    std::os::unix::fs::symlink(tmp.path().join("db"), root.join("escaped"))?;
    let mut req = request("");
    req.repo_path = Some(root.display().to_string());
    let id = &e.create_workspace(req).await?.id;
    let draft = view(&e, id).protocol.unwrap();
    assert_eq!(draft.status, "draft");
    assert_eq!(draft.mutation_checks.len(), 8);
    assert!(draft.mutation_checks.iter().all(|c| c.passed));
    fs::write(root.join("Cargo.toml"), "# changed")?;
    assert!(e.approve_protocol(id).await.is_err());
    e.scan_protocol(id, None).await?;
    e.approve_protocol(id).await?;
    assert_eq!(
        view(&e, id).protocol.unwrap().frozen_hash.unwrap().len(),
        64
    );
    for file in ["../db", "escaped", "/etc/passwd"] {
        assert!(e.files(id, Some(file.into())).await.is_err());
    }
    let files = e.files(id, Some("input".into())).await?;
    assert_eq!(files["preview"].as_str().unwrap().len(), 65536);
    Ok(())
}
