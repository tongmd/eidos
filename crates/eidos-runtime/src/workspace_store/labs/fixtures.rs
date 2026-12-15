use super::*;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};

#[derive(Clone, Copy)]
struct Sale {
    building: u64,
    size: f64,
    target: f64,
}
fn sales() -> Vec<Sale> {
    (101..=120)
        .flat_map(|building| {
            (0..10).map(move |i| {
                let size = f64::from(i) * 0.5;
                let shift = if building == 117 {
                    35.0
                } else {
                    (building % 5) as f64 - 2.0
                };
                Sale {
                    building,
                    size,
                    target: 100.0 + size + 20.0 * (building % 2) as f64 + shift,
                }
            })
        })
        .collect()
}
fn predict(train: &[Sale], row: Sale, grouped: bool) -> f64 {
    let rows = train.iter().filter(|r| {
        if grouped {
            r.building % 2 == row.building % 2
        } else {
            r.building == row.building
        }
    });
    let (sum, n) = rows.fold((0., 0), |(s, n), r| (s + r.target - r.size, n + 1));
    row.size
        + if n == 0 {
            train.iter().map(|r| r.target - r.size).sum::<f64>() / train.len() as f64
        } else {
            sum / n as f64
        }
}
fn r2(pairs: &[(f64, f64)]) -> f64 {
    let mean = pairs.iter().map(|p| p.0).sum::<f64>() / pairs.len() as f64;
    1. - pairs.iter().map(|(y, p)| (y - p).powi(2)).sum::<f64>()
        / pairs.iter().map(|(y, _)| (y - mean).powi(2)).sum::<f64>()
}
pub(super) fn validation(trial: &str, args: &Value) -> Result<Outcome> {
    let data = sales();
    let mut out = Outcome::new(trial);
    let folds = args
        .get("folds")
        .map_or(Ok(5), |v| v.as_u64().context("integer fold count"))? as usize;
    ensure!((2..=20).contains(&folds), "invalid fold count");
    if trial == "random_cv_split" {
        let mut rows = data.clone();
        rows.shuffle(&mut StdRng::seed_from_u64(42));
        let mut pairs = vec![];
        let mut overlap = BTreeSet::new();
        for f in 0..folds {
            let (test, train): (Vec<_>, Vec<_>) = rows
                .iter()
                .copied()
                .enumerate()
                .partition(|(i, _)| i % folds == f);
            let train = train.into_iter().map(|(_, r)| r).collect::<Vec<_>>();
            for (_, r) in test {
                if train.iter().any(|x| x.building == r.building) {
                    overlap.insert(r.building);
                }
                pairs.push((r.target, predict(&train, r, false)));
            }
        }
        let (test, train): (Vec<_>, Vec<_>) = data.into_iter().partition(|x| x.building == 117);
        let heldout = r2(&test
            .iter()
            .map(|r| (r.target, predict(&train, *r, false)))
            .collect::<Vec<_>>());
        ensure!(overlap.contains(&117), "no leakage witness");
        out.refute(
            "c_random_cv",
            json!({"building":117,"label":"Building 117","overlap":overlap}),
        );
        out.card = json!({"random_cv_r2":r2(&pairs),"heldout_building_117_r2":heldout,"overlapping_groups":overlap});
    } else {
        ensure!(
            matches!(trial, "group_oof_cv" | "invoke_strategy"),
            "unknown validation trial"
        );
        let mut results = vec![];
        let mut wins = 0;
        for seed in [17, 29, 43, 61, 89] {
            let mut groups = (101..=120).collect::<Vec<_>>();
            groups.shuffle(&mut StdRng::seed_from_u64(seed));
            let mut base = vec![];
            let mut grouped = vec![];
            for f in 0..folds {
                let (test, train): (Vec<_>, Vec<_>) = data.iter().copied().partition(|x| {
                    groups.iter().position(|b| *b == x.building).unwrap() % folds == f
                });
                for row in test {
                    ensure!(
                        train.iter().all(|x| x.building != row.building),
                        "group leakage"
                    );
                    base.push((row.target, predict(&train, row, false)));
                    grouped.push((row.target, predict(&train, row, true)));
                }
            }
            ensure!(base.len() == data.len(), "incomplete OOF");
            let (b, g) = (r2(&base), r2(&grouped));
            wins += i32::from(g > b);
            results.push(json!({"seed":seed,"baseline_r2":b,"group_oof_r2":g,"rows":base.len()}));
        }
        // Tutorial sign model: P(win | gain)=2/3 vs 1/3, prior odds 1.
        let odds = 2f64.powi(2 * wins - results.len() as i32);
        let posterior = (100. * odds / (1. + odds)).round() / 100.;
        out.card = json!({"paired_results":results,"folds":folds,"cross_group_leakage":0,"wins":wins,"posterior":posterior});
        if trial == "invoke_strategy" {
            out.invoke = Some("group_oof_transform".into());
        } else {
            out.establish(
                "c_group_oof",
                "Every row scored once with disjoint training and evaluation buildings.",
            );
            out.verdicts
                .push(("c_group_oof_gain".into(), posterior, None, None));
            out.promote(
                "group_oof_transform",
                "(feature, group_key, folds)",
                "Fit on disjoint building folds",
                "Building ID and neighborhood feature",
                "Row coverage and group isolation",
                "partition, fit, transform, predict, align, check",
                6,
            );
        }
    }
    out.state = Some(out.card.clone());
    Ok(out)
}

fn schedules(atomic: bool) -> (usize, Vec<Value>) {
    // Each client has one read and one commit. Choose A's two slots.
    let mut failed = vec![];
    let mut count = 0;
    for same in [false, true] {
        for capacity in [2, 1] {
            for (i, j) in [(0, 2), (0, 1), (0, 3), (1, 2), (1, 3), (2, 3)] {
                count += 1;
                let mut balance = capacity;
                let mut seen = [None; 2];
                let mut reads = [None; 2];
                let mut replies = [false; 2];
                let mut grants = 0;
                let mut trace = vec![];
                for slot in 0..4 {
                    let c = usize::from(slot != i && slot != j);
                    let key = if same { 0 } else { c };
                    let op = if let Some(before) = reads[c] {
                        let ok = if atomic {
                            seen[key].unwrap_or(balance > 0)
                        } else {
                            before > 0
                        };
                        if ok && (!atomic || seen[key].is_none()) {
                            balance -= 1;
                            grants += 1;
                        }
                        seen[key] = Some(ok);
                        replies[c] = ok;
                        "commit"
                    } else {
                        reads[c] = Some(balance);
                        "read"
                    };
                    trace.push(json!({"client":c,"key":key,"op":op,"balance":balance}));
                }
                if balance < 0 || same && (grants > 1 || replies[0] != replies[1]) {
                    failed.push(
                        json!({"schedule":count,"trace":trace,"capacity":capacity,"grants":grants}),
                    );
                }
            }
        }
    }
    (count, failed)
}
pub(super) fn reservations(trial: &str, args: &Value) -> Result<Outcome> {
    let mut out = Outcome::new(trial);
    let atomic = trial != "naive_interleaving";
    let (total, failed) = schedules(atomic);
    out.card = json!({"schedules":total,"passed":total-failed.len(),"violations":failed.len()});
    match trial {
        "naive_interleaving" => {
            let witness = failed
                .iter()
                .find(|v| v["schedule"] == 7)
                .context("no witness")?
                .clone();
            out.card["counterexample"] = witness.clone();
            out.refute("c_naive", witness);
        }
        "cas_receipt_exhaust" | "invoke_strategy" => {
            ensure!(failed.is_empty() && total == 24, "failed schedule");
            if trial == "invoke_strategy" {
                let key = args["key"].as_str().unwrap_or("demo");
                let units = args["units"].as_u64().unwrap_or(1);
                ensure!(units > 0 && !key.is_empty(), "invalid reservation");
                let mut receipts = std::collections::BTreeMap::new();
                let mut balance = units;
                for _ in 0..2 {
                    receipts.entry(key).or_insert_with(|| {
                        balance -= units;
                        units
                    });
                }
                out.card["receipt"] =
                    json!({"key":key,"units":units,"balance":balance,"grants":receipts.len()});
                out.invoke = Some("reserve_once".into());
            } else {
                out.establish(
                    "c_receipt",
                    "Every bounded two-client schedule preserves balance and retry identity.",
                );
                out.promote(
                    "reserve_once",
                    "(key, units)",
                    "Reserve once across identical retries",
                    "Stable request key and amount",
                    "Nonnegative balance and receipt identity",
                    "check key, validate, debit, record, commit",
                    5,
                );
            }
        }
        _ => anyhow::bail!("unknown reservation trial"),
    }
    out.state = Some(out.card.clone());
    Ok(out)
}
