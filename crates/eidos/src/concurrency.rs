use anyhow::{Context, Result, ensure};
use eidos_runtime::{
    core::ir::{NoiseModel, Value, input},
    kernel::{Kernel, Submit},
    ledger::{Ledger, Overloaded},
    oracle::Measurement,
};
use serde_json::{Value as Json, json};
use std::{
    sync::{
        Barrier,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

const READERS: usize = 64;
const WRITERS: usize = 16;
const SUBMISSIONS: usize = 32;
const RESERVATIONS: usize = 32;
const BUDGET: u64 = 384_000;

fn latency(mut nanos: Vec<u64>) -> Json {
    nanos.sort_unstable();
    let quantile = |n: usize| nanos[(nanos.len() - 1) * n / 100] as f64 / 1000.0;
    json!({"p50_us":quantile(50),"p95_us":quantile(95),"p99_us":quantile(99),"samples":nanos.len()})
}

async fn retry<T>(mut job: impl AsyncFnMut() -> Result<T>) -> Result<T> {
    loop {
        match job().await {
            Err(e) if e.is::<Overloaded>() => tokio::task::yield_now().await,
            result => return result,
        }
    }
}

pub async fn run() -> Result<Json> {
    let runtime = tokio::runtime::Handle::current();
    let mut report = tokio::task::spawn_blocking(move || run_threads(runtime)).await??;
    report["workspaces"] = run_workspaces().await?;
    report["keyed_reservations"] = run_keyed().await?;
    Ok(report)
}

fn run_threads(runtime: tokio::runtime::Handle) -> Result<Json> {
    let temp = tempfile::tempdir()?;
    let db = temp.path().join("stress.redb");
    let kernel = Kernel::new(Ledger::open_with_budget(&db, BUDGET)?);
    let same = runtime.block_on(kernel.reserve(input(0.0), 1000, Some("shared")))?;
    let start = Barrier::new(READERS + WRITERS + 1);
    let done = AtomicBool::new(false);
    let (n_reads, read_times, write_times, elapsed) = std::thread::scope(|scope| {
        let readers: Vec<_> = (0..READERS)
            .map(|_| {
                scope.spawn(|| {
                    start.wait();
                    let mut count = 0;
                    let mut timings = Vec::new();
                    let mut previous = 0;
                    while !done.load(Ordering::Relaxed) {
                        for _ in 0..128 {
                            let time = Instant::now();
                            kernel.ledger.with_view(|state| {
                                assert!(state.mutations >= previous);
                                assert!(state.lab.spent_units <= BUDGET);
                                assert!(state.commits <= state.mutations);
                                previous = state.mutations;
                                std::hint::black_box(state.chain_head);
                            });
                            if count % 256 == 0 {
                                timings.push(time.elapsed().as_nanos() as u64);
                            }
                            count += 1;
                        }
                        std::thread::yield_now();
                    }
                    (count, timings)
                })
            })
            .collect();
        let writers: Vec<_> = (0..WRITERS)
            .map(|thread| {
                let (runtime, kernel, start) = (&runtime, &kernel, &start);
                scope.spawn(move || -> Result<(usize, Vec<u64>)> {
                    start.wait();
                    runtime.block_on(async {
                        let mut times = Vec::new();
                        let mut exhausted = 0;
                        for i in 0..SUBMISSIONS {
                            let start = Instant::now();
                            retry(async || {
                                kernel
                                    .submit(Submit {
                                        source_code: format!("(+ x {})", thread * SUBMISSIONS + i),
                                        lang: Default::default(),
                                        parent_id: None,
                                        rationale: String::new(),
                                    })
                                    .await
                            })
                            .await?;
                            times.push(start.elapsed().as_nanos() as u64);
                        }
                        for i in 0..RESERVATIONS {
                            let start = Instant::now();
                            let key = format!("{thread}/{i}");
                            match retry(async || kernel.reserve(input(1.0), 1000, Some(&key)).await)
                                .await
                            {
                                Ok(_) => times.push(start.elapsed().as_nanos() as u64),
                                Err(e) if e.to_string() == "BudgetExhausted" => exhausted += 1,
                                Err(e) => return Err(e),
                            }
                        }
                        retry(async || {
                            kernel
                                .settle(
                                    same,
                                    Ok(Measurement {
                                        outcome: Value::Float(0.0),
                                        noise_model: NoiseModel::Exact,
                                    }),
                                )
                                .await
                        })
                        .await?;
                        Ok((exhausted, times))
                    })
                })
            })
            .collect();
        let before = Instant::now();
        start.wait();
        let completed: Vec<_> = writers.into_iter().map(|writer| writer.join()).collect();
        let elapsed = before.elapsed().as_secs_f64();
        done.store(true, Ordering::Relaxed);
        let mut n_reads = 0;
        let mut read_times = Vec::new();
        for reader in readers {
            let (count, times) = reader.join().expect("reader invariant");
            n_reads += count;
            read_times.extend(times);
        }
        let mut write_times = Vec::new();
        let mut exhausted = 0;
        for writer in completed {
            let (n, times) = writer.map_err(|_| anyhow::anyhow!("writer panicked"))??;
            exhausted += n;
            write_times.extend(times);
        }
        ensure!(
            exhausted == WRITERS * RESERVATIONS - (BUDGET as usize / 1000 - 1),
            "incorrect budget rejection count"
        );
        Ok::<_, anyhow::Error>((n_reads, read_times, write_times, elapsed))
    })?;
    let live = kernel.ledger.view();
    let theories = WRITERS * SUBMISSIONS;
    ensure!(live.lab.theories.len() == theories, "lost theory updates");
    ensure!(
        live.lab.trials.len() == BUDGET as usize / 1000 && live.lab.spent_units == BUDGET,
        "missing reservations or overspend"
    );
    ensure!(live.lab.observations.len() == 1, "duplicate settlement");
    ensure!(
        live.lab
            .theories
            .values()
            .all(|t| t.evaluation.rows.len() == 1),
        "missed regression update"
    );
    ensure!(
        live.mutations == (theories + live.lab.trials.len() + 1) as u64,
        "unexpected journal count"
    );
    ensure!(live.commits < live.mutations, "batching was not exercised");
    drop(kernel);
    let reopened = Ledger::open(&db)?;
    let restored = reopened.view();
    ensure!(
        restored.chain_head == live.chain_head
            && restored.mutations == live.mutations
            && restored.lab.spent_units == BUDGET
            && restored.lab.observations.len() == 1,
        "replay integrity failure"
    );
    let observation = restored.lab.trials[&same]
        .observation
        .context("missing durable settlement")?;
    ensure!(
        observation == restored.lab.observations[0].0,
        "settlement hash mismatch"
    );
    Ok(json!({
        "reader_threads": READERS, "writer_threads": WRITERS, "elapsed_s":elapsed,
        "reads": n_reads, "reads_per_second": n_reads as f64 / elapsed,
        "writes": live.mutations - 1, "writes_per_second": (live.mutations - 1) as f64 / elapsed,
        "read_latency":latency(read_times), "submit_and_reserve_latency":latency(write_times),
        "redb_commits":live.commits, "chain_head":live.chain_head,
        "assertions":{"lost_updates":0,"budget_overspend":0,"duplicate_settlements":0,"hash_chain_integrity":true}
    }))
}

async fn run_workspaces() -> Result<Json> {
    use eidos_graph::NodeKind;
    use eidos_runtime::workspace_store::{CreateWorkspaceReq, Stale, WorkspaceEngine, WorkspaceOp};
    use std::sync::{Arc, atomic::AtomicUsize};

    const COUNT: usize = 4;
    const EDITS: usize = 16;
    const WORKSPACE_BUDGET: u64 = 2;
    let dir = tempfile::tempdir()?;
    let engine = WorkspaceEngine::open(dir.path().join("graph.redb"))?;
    let mut ids = Vec::new();
    for index in 0..COUNT {
        let workspace = engine
            .create_workspace(CreateWorkspaceReq {
                title: format!("Stress workspace {index}"),
                goal: "Verify concurrent edits and budget reservations".into(),
                domain: "Ecology".into(),
                budget: WORKSPACE_BUDGET,
                preset: Some("dugongs-growth".into()),
                ..Default::default()
            })
            .await?;
        ids.push(workspace.id);
    }
    let initial_nodes = engine.with_workspace(&ids[0], |_, graph| graph.nodes().len())?;
    let ids = Arc::new(ids);
    let stale = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(READERS + 1));
    let mut readers = Vec::new();
    for reader in 0..READERS {
        let (ids, engine, done, start) = (ids.clone(), engine.clone(), done.clone(), start.clone());
        readers.push(std::thread::spawn(move || -> Result<_> {
            start.wait();
            let mut times = Vec::new();
            let mut reads = 0;
            let mut heads = [0; COUNT];
            while !done.load(Ordering::Acquire) {
                for _ in 0..COUNT {
                    let i = (reads + reader) % COUNT;
                    let now = Instant::now();
                    engine.with_workspace(&ids[i], |info, graph| {
                        assert!(info.seq >= heads[i]);
                        assert!(info.spent + info.reserved <= WORKSPACE_BUDGET);
                        heads[i] = info.seq;
                        std::hint::black_box(graph.nodes().len());
                    })?;
                    if reads % 127 == 0 {
                        times.push(now.elapsed().as_nanos() as u64);
                    }
                    reads += 1;
                }
                std::thread::yield_now();
            }
            Ok((reads, times))
        }));
    }
    let before = Instant::now();
    start.wait();
    let mut writers = tokio::task::JoinSet::new();
    for writer in 0..WRITERS {
        let (engine, ids, stale) = (engine.clone(), ids.clone(), stale.clone());
        writers.spawn(async move {
            let mut times = Vec::new();
            for edit in 0..EDITS {
                let id = &ids[(writer + edit) % COUNT];
                let key = format!("writer/{writer}/edit/{edit}");
                let op = WorkspaceOp::AddNode {
                    node: NodeKind::Observable {
                        schema: json!({"title":key}),
                        unit: None,
                    },
                };
                let begin = Instant::now();
                loop {
                    let expected = engine.with_workspace(id, |info, _| info.seq)?;
                    match engine
                        .mutate_workspace(id, expected, &key, op.clone())
                        .await
                    {
                        Err(error) if error.is::<Overloaded>() => tokio::task::yield_now().await,
                        Err(error) if error.is::<Stale>() => {
                            stale.fetch_add(1, Ordering::Relaxed);
                        }
                        other => {
                            other?;
                            break;
                        }
                    }
                }
                times.push(begin.elapsed().as_nanos() as u64);
            }
            for id in ids.iter() {
                let begin = Instant::now();
                loop {
                    match engine.step_workspace(id).await {
                        Err(error) if error.is::<Overloaded>() => tokio::task::yield_now().await,
                        Ok(_) => {
                            times.push(begin.elapsed().as_nanos() as u64);
                        }
                        Err(error) if error.is::<Stale>() => {
                            stale.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(error) if error.to_string() == "BudgetExhausted" => break,
                        Err(error) => return Err(error),
                    }
                }
            }
            Ok::<_, anyhow::Error>(times)
        });
    }
    let writer_result = async {
        let mut times = Vec::new();
        while let Some(result) = writers.join_next().await {
            times.extend(result??);
        }
        Ok::<_, anyhow::Error>(times)
    }
    .await;
    done.store(true, Ordering::Release);
    let elapsed = before.elapsed().as_secs_f64();
    let mut n_reads = 0;
    let mut read_times = Vec::new();
    for reader in readers {
        let (count, times) = reader
            .join()
            .map_err(|_| anyhow::anyhow!("workspace reader failed"))??;
        n_reads += count;
        read_times.extend(times);
    }
    let write_times = writer_result?;
    for id in ids.iter() {
        engine.with_workspace(id, |info, graph| {
            ensure!(
                info.spent == WORKSPACE_BUDGET && info.reserved == 0,
                "missing settlement or budget overspend"
            );
            ensure!(
                graph.nodes().len()
                    == initial_nodes + WRITERS * EDITS / COUNT + WORKSPACE_BUDGET as usize,
                "lost graph updates"
            );
            ensure!(
                info.seq == 1 + (WRITERS * EDITS / COUNT) as u64 + 2 * WORKSPACE_BUDGET,
                "duplicate or missing event"
            );
            Ok(())
        })??;
    }
    let rejections = stale.load(Ordering::Relaxed);
    ensure!(rejections > 0, "no workspace CAS conflicts were exercised");
    let writes = WRITERS * EDITS + COUNT * 2 * WORKSPACE_BUDGET as usize;
    Ok(
        json!({"workspace_count":COUNT,"reads":n_reads,"writes":writes,"elapsed_s":elapsed,
        "reads_per_second":n_reads as f64/elapsed,"writes_per_second":writes as f64/elapsed,
        "read_latency":latency(read_times),"write_latency":latency(write_times),
        "redb_commits":engine.commits(),"stale_cas_rejections":rejections,
        "assertions":{"lost_updates":0,"budget_overspend":0,"duplicate_settlements":0}}),
    )
}

async fn run_keyed() -> Result<Json> {
    use eidos_runtime::workspace_store::{CreateWorkspaceReq, WorkspaceEngine};
    use std::{collections::BTreeSet, sync::Arc};
    const LIMIT: u64 = 64;
    let dir = tempfile::tempdir()?;
    let ledger = Ledger::open(dir.path().join("shared.redb"))?;
    let e = WorkspaceEngine::open_shared(ledger.db())?;
    let id = Arc::new(
        e.create_workspace(CreateWorkspaceReq {
            title: "Keyed contention".into(),
            goal: "Retry settlement".into(),
            domain: "concurrency".into(),
            preset: Some("zero-double-spend".into()),
            budget: LIMIT,
            ..Default::default()
        })
        .await?
        .id,
    );
    let view = || e.get_workspace_view(&id, 0, &BTreeSet::new());
    let claims = view()?.claims;
    let mut jobs = tokio::task::JoinSet::new();
    for n in 0..LIMIT * 4 {
        let (e, id) = (e.clone(), id.clone());
        jobs.spawn(async move { e.reserve_run(&id, &format!("r{}", n % LIMIT), 1).await });
    }
    let mut runs = vec![];
    while let Some(result) = jobs.join_next().await {
        runs.push(result??);
    }
    ensure!(view()?.workspace.reserved == LIMIT, "lost reservation");
    ensure!(
        e.reserve_run(&id, "overspend", 1).await.is_err(),
        "budget overspend"
    );
    let mut jobs = tokio::task::JoinSet::new();
    for r in runs {
        let (e, id) = (e.clone(), id.clone());
        jobs.spawn(async move { e.settle_run(&id, &r, true).await });
    }
    for i in 0..LIMIT {
        let (e, id) = (e.clone(), id.clone());
        jobs.spawn(async move {
            e.run_trial(
                &id,
                "simulate_infra_error",
                Json::Null,
                Some(format!("failure{}", i % 16)),
            )
            .await
        });
    }
    let mut receipts = BTreeSet::new();
    while let Some(result) = jobs.join_next().await {
        receipts.insert(result??.seq);
    }
    let after = view()?;
    ensure!(
        after.workspace.spent == LIMIT && after.workspace.reserved == 0,
        "budget mismatch"
    );
    ensure!(
        after.workspace.seq == 1 + 2 * LIMIT + 16 && receipts.len() == LIMIT as usize + 16,
        "duplicate or missing settlements"
    );
    ensure!(
        after.claims == claims && after.stream.len() == 16,
        "failure changed belief or lost events"
    );
    Ok(
        json!({"distinct_runs":LIMIT,"duplicate_attempts":LIMIT*3,"infra_errors":16,"assertions":{
            "lost_updates":0,"budget_overspend":0,"duplicate_settlements":0,"infra_error_belief_corruption":0
        }}),
    )
}
