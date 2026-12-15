mod bench;
mod concurrency;
mod episode;
mod eval_compare;
mod export;
mod instrument;
mod lab;
mod mcp;
mod real_oracle;
mod server;
mod strategy_cli;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use eidos_runtime::{ledger::Ledger, workspace_store::WorkspaceEngine};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about = "Eidos — Open-World Epistemic Graph Research Harness")]
struct Args {
    #[command(subcommand)]
    command: Commands,
}
#[derive(Subcommand)]
enum Commands {
    BenchConcurrency,
    InvokeStrategy {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        workspace: String,
        #[arg(long)]
        strategy: String,
        #[arg(long, default_value = "{}")]
        args: serde_json::Value,
    },
    EvalCompare(eval_compare::Options),
    Mcp {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long, default_value_t = 32.0)]
        budget: f64,
        #[arg(long)]
        oracle_program: Option<PathBuf>,
        #[arg(
            long = "oracle-arg",
            allow_hyphen_values = true,
            requires = "oracle_program"
        )]
        oracle_args: Vec<String>,
        #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u64).range(1..=600))]
        oracle_timeout_secs: u64,
    },
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 19520)]
        port: u16,
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        seed_demo: bool,
    },
    Bench {
        #[arg(long, default_value_t = 80)]
        episodes: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Run {
        #[arg(long)]
        db: Option<PathBuf>,
        #[arg(long)]
        workdir: Option<PathBuf>,
    },
    Replay {
        #[arg(long)]
        db: PathBuf,
        #[arg(long)]
        at: u64,
        #[arg(long)]
        diff_from: Option<u64>,
    },
    Export {
        #[arg(long)]
        db: PathBuf,
        #[arg(long, value_enum, default_value = "markdown")]
        format: export::Format,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    Status {
        #[arg(long)]
        db: PathBuf,
    },
}
fn default_db() -> Result<PathBuf> {
    Ok(
        PathBuf::from(std::env::var_os("HOME").context("HOME is unavailable; pass --db")?)
            .join(".eidos/eidos.redb"),
    )
}
fn open(path: Option<PathBuf>) -> Result<Ledger> {
    Ledger::open(path.map_or_else(default_db, Ok)?)
}
fn emit(output: Option<PathBuf>, text: &str) -> Result<()> {
    if let Some(path) = output {
        std::fs::write(path, text)?;
    } else {
        print!("{text}");
    }
    Ok(())
}
#[tokio::main]
async fn main() -> Result<()> {
    match Args::parse().command {
        Commands::InvokeStrategy {
            db,
            workspace,
            strategy,
            args,
        } => println!(
            "{}",
            strategy_cli::invoke(db, workspace, strategy, args).await?
        ),
        Commands::BenchConcurrency => println!(
            "{}",
            serde_json::to_string_pretty(&concurrency::run().await?)?
        ),
        Commands::EvalCompare(options) => eval_compare::run(options).await?,
        Commands::Mcp {
            db,
            budget,
            oracle_program,
            oracle_args,
            oracle_timeout_secs,
        } => {
            let path = db.map_or_else(default_db, Ok)?;
            let ledger = Ledger::open_with_budget(&path, eidos_runtime::kernel::units(budget)?)?;
            let workspaces = WorkspaceEngine::open_shared(ledger.db())?.with_cli_db(&path)?;
            strategy_cli::listen(&path, workspaces.clone())?;
            mcp::serve(
                eidos_runtime::kernel::Kernel::new(ledger),
                workspaces,
                episode::Episode::new(
                    oracle_program,
                    oracle_args,
                    std::time::Duration::from_secs(oracle_timeout_secs),
                ),
            )
            .await?;
        }
        Commands::Serve {
            host,
            port,
            db,
            seed_demo,
        } => {
            let path = db.map_or_else(default_db, Ok)?;
            let ledger = Ledger::open(&path)?;
            let workspaces = WorkspaceEngine::open_shared(ledger.db())?.with_cli_db(&path)?;
            strategy_cli::listen(&path, workspaces.clone())?;
            server::serve(&host, port, ledger, workspaces, seed_demo).await?;
        }
        Commands::Bench {
            episodes,
            seed,
            json,
            output,
        } => {
            let report = bench::run(episodes, seed)?;
            if json || output.is_some() {
                emit(output, &(serde_json::to_string_pretty(&report)? + "\n"))?;
            } else {
                println!(
                    "{} paired episodes per suite · seed {}",
                    report.episodes, report.seed
                );
                for suite in report.suites {
                    println!("\n{}", suite.name);
                    for method in suite.methods {
                        println!(
                            "  {}  {:.1} steps/s  {:.3} ms/step  {}",
                            method.method,
                            method.steps_per_second,
                            method.ms_per_step,
                            serde_json::to_string(&method.metrics)?
                        );
                    }
                }
            }
        }
        Commands::Run { db, workdir } => {
            let workdir = workdir.map_or_else(std::env::current_dir, Ok)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&real_oracle::run(open(db)?, &workdir).await?)?
            );
        }
        Commands::Replay { db, at, diff_from } => {
            let ledger = Ledger::open(db)?;
            if let Some(from) = diff_from {
                println!("{}", serde_json::to_string_pretty(&ledger.diff(from, at)?)?);
            } else {
                println!("{}", serde_json::to_string_pretty(&ledger.replay_at(at)?)?);
            }
        }
        Commands::Export { db, format, output } => emit(
            output,
            &export::render(&Ledger::open(db)?.snapshot(), format)?,
        )?,
        Commands::Status { db } => {
            let state = Ledger::open(db)?.snapshot();
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "seq":state.seq,"nodes":state.graph.nodes().len(),"frames":state.beliefs.frames.len(),
                    "mdl_bits":state.graph.total_mdl(),"steps":state.steps,"observations":state.observations.len(),
                    "open_attempt":state.open_attempt,"stop":state.stop,
                }))?
            );
        }
    }
    Ok(())
}
