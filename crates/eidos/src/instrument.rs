use anyhow::{Context, Result, bail, ensure};
use eidos_runtime::{
    core::{
        expr::{Expr, canonicalize},
        ir::{ContentHash, input},
    },
    kernel::Kernel,
};
use eidos_sandbox::Language;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, process::Stdio, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Deserialize)]
#[serde(tag = "instrument", content = "payload", rename_all = "snake_case")]
pub enum Instrument {
    EggSimplify {
        expression: String,
    },
    Z3Divergence {
        left: ContentHash,
        right: ContentHash,
        min: f64,
        max: f64,
    },
}

pub async fn call(kernel: &Kernel, instrument: Instrument) -> Result<Value> {
    match instrument {
        Instrument::EggSimplify { expression } => {
            tokio::task::spawn_blocking(move || {
                let expr = Expr::parse(&expression)?;
                let (_, simplified) = canonicalize(&[expr])?.pop().context("no simplification")?;
                Ok(json!({"expression": simplified.to_string()}))
            })
            .await?
        }
        Instrument::Z3Divergence {
            left,
            right,
            min,
            max,
        } => {
            ensure!(
                min.is_finite() && max.is_finite() && min <= max,
                "invalid witness bounds"
            );
            let snapshot = kernel.ledger.view();
            let a = snapshot
                .lab
                .theories
                .get(&left)
                .context("unknown left theory")?;
            let b = snapshot
                .lab
                .theories
                .get(&right)
                .context("unknown right theory")?;
            ensure!(
                a.theory.lang == Language::Expr && b.theory.lang == Language::Expr,
                "Z3 translation requires two expr theories"
            );
            let left_smt = translate(&Expr::parse(&a.theory.source_code)?)?;
            let right_smt = translate(&Expr::parse(&b.theory.source_code)?)?;
            let smt = format!(
                "(set-option :timeout 1500)\n(set-option :pp.decimal true)\n(set-option :pp.decimal_precision 17)\n(declare-const x Real)\n(assert (and (<= {} x) (<= x {})))\n(assert (not (= {left_smt} {right_smt})))\n(check-sat)\n(get-value (x))\n",
                real(min)?,
                real(max)?
            );
            let output = solver(&smt).await?;
            let mut lines = output.lines();
            match lines.next() {
                Some("unsat") => Ok(json!({"status": "unsat_in_real_arithmetic"})),
                Some("unknown") => Ok(json!({"status": "unknown"})),
                Some("sat") => {
                    let rest = lines.collect::<Vec<_>>().join(" ");
                    let tokens: Vec<_> = rest
                        .split(|c: char| c.is_ascii_whitespace() || matches!(c, '(' | ')'))
                        .filter(|s| !s.is_empty())
                        .collect();
                    let x = match tokens.as_slice() {
                        ["x", n] => n.trim_end_matches('?').parse::<f64>()?,
                        ["x", "-", n] => -n.trim_end_matches('?').parse::<f64>()?,
                        _ => return Ok(json!({"status": "unverified"})),
                    };
                    if !(min..=max).contains(&x) {
                        return Ok(json!({"status": "unverified"}));
                    }
                    let action = input(x);
                    match (a.compiled.predict(&action), b.compiled.predict(&action)) {
                        (Ok(a), Ok(b)) if a != b => {
                            Ok(json!({"status":"verified", "action": action, "left":a, "right":b}))
                        }
                        _ => Ok(json!({"status": "unverified"})),
                    }
                }
                _ => bail!("unexpected Z3 output"),
            }
        }
    }
}

fn real(n: f64) -> Result<String> {
    ensure!(n.is_finite(), "nonfinite SMT literal");
    let abs = n.abs().to_string();
    Ok(if n < 0.0 { format!("(- {abs})") } else { abs })
}

fn translate(expr: &Expr) -> Result<String> {
    match expr {
        Expr::Atom(x) if x == "x" => Ok(x.clone()),
        Expr::Atom(x) => real(match x.as_str() {
            "true" => 1.0,
            "false" => 0.0,
            "pi" => std::f64::consts::PI,
            "e" => std::f64::consts::E,
            _ => x
                .parse()
                .context("Z3 divergence supports only the input x")?,
        }),
        Expr::Apply(op, args) => {
            let args = args.iter().map(translate).collect::<Result<Vec<_>>>()?;
            Ok(match (op.as_str(), args.as_slice()) {
                ("+" | "*" | "-" | "/", _) => format!("({op} {})", args.join(" ")),
                ("<" | "<=" | ">" | ">=" | "=", [a, b]) => format!("(ite ({op} {a} {b}) 1 0)"),
                ("if", [test, a, b]) => format!("(ite (= {test} 0) {b} {a})"),
                ("abs", [a]) => format!("(ite (< {a} 0) (- {a}) {a})"),
                ("min" | "max", [a, b]) => format!(
                    "(ite ({} {a} {b}) {a} {b})",
                    if op == "min" { "<" } else { ">" }
                ),
                _ => bail!("Z3 translation unsupported for {op}"),
            })
        }
    }
}

async fn solver(smt: &str) -> Result<String> {
    ensure!(smt.len() <= 128 * 1024, "SMT query too large");
    let path = Path::new("/opt/homebrew/bin/z3");
    let program = if path.is_file() {
        path
    } else {
        Path::new("z3")
    };
    let mut child = tokio::process::Command::new(program)
        .args(["-in", "-smt2"])
        .kill_on_drop(true)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .context("Z3 is required for z3_divergence; install z3 on PATH")?;
    let mut stdin = child.stdin.take().context("missing Z3 stdin")?;
    let mut stdout = child.stdout.take().context("missing Z3 stdout")?.take(8193);
    tokio::time::timeout(Duration::from_secs(3), async {
        let (_, output) = tokio::try_join!(
            async move {
                stdin.write_all(smt.as_bytes()).await?;
                stdin.shutdown().await
            },
            async move {
                let mut output = Vec::new();
                stdout.read_to_end(&mut output).await?;
                Ok(output)
            }
        )?;
        ensure!(output.len() <= 8192, "Z3 output exceeds bounds");
        child.wait().await?;
        Ok(String::from_utf8(output)?)
    })
    .await
    .context("Z3 timed out")?
}
