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
    tokio::task::spawn_blocking(move || run_threads(runtime)).await?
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
