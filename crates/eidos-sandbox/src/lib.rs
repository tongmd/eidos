mod expression;

use anyhow::{Context, Result, bail, ensure};
use eidos_core::{ir::Inputs, stats::Prediction};
use serde::{Deserialize, Serialize};
use std::{
    io::Cursor,
    sync::{Arc, Weak},
    time::Duration,
};
use wasmtime::{Config, Engine, Instance, Module, Store, StoreLimits, StoreLimitsBuilder};

const PAYLOAD_LIMIT: usize = 32768;
const MEMORY_LIMIT: usize = 16 * 1024 * 1024;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Language {
    #[default]
    Expr,
    Wat,
    Rust,
}

pub struct Compiled {
    module: Module,
    variables: Option<Vec<String>>,
}
impl Compiled {
    pub fn predict(&self, inputs: &Inputs) -> Result<Prediction> {
        let bytes = match &self.variables {
            Some(variables) => expression::encode_inputs(variables, inputs)?,
            None => rmp_serde::to_vec_named(inputs)?,
        };
        ensure!(bytes.len() <= PAYLOAD_LIMIT, "ABI v1 input exceeds 32 KiB");
        let mut store = Store::new(
            self.module.engine(),
            StoreLimitsBuilder::new()
                .memory_size(MEMORY_LIMIT)
                .instances(1)
                .memories(1)
                .tables(1)
                .table_elements(4096)
                .trap_on_grow_failure(true)
                .build(),
        );
        store.limiter(|limits: &mut StoreLimits| limits);
        store.set_fuel(1_000_000)?;
        store.set_epoch_deadline(100);
        let guest = Instance::new(&mut store, &self.module, &[])
            .map_err(|e| anyhow::anyhow!("instantiate theory: {e:#}"))?;
        let memory = guest
            .get_memory(&mut store, "memory")
            .context("missing memory export")?;
        let alloc = guest.get_typed_func::<i32, i32>(&mut store, "alloc")?;
        let predict = guest.get_typed_func::<(i32, i32), i64>(&mut store, "predict")?;
        let len = bytes.len() as i32;
        let ptr = alloc.call(&mut store, len)?;
        memory.write(&mut store, ptr as u32 as usize, &bytes)?;
        let output = predict.call(&mut store, (ptr, len))? as u64;
        let (ptr, len) = ((output >> 32) as usize, (output as u32) as usize);
        ensure!(
            (1..=PAYLOAD_LIMIT).contains(&len),
            "ABI v1 output exceeds bounds"
        );
        let end = ptr.checked_add(len).context("ABI v1 output overflow")?;
        let bytes = memory
            .data(&store)
            .get(ptr..end)
            .context("ABI v1 output outside memory")?;
        let mut decoder = rmp_serde::Deserializer::new(Cursor::new(bytes));
        decoder.set_max_depth(48);
        let prediction = Prediction::deserialize(&mut decoder)?;
        ensure!(
            decoder.position() == len as u64,
            "trailing ABI v1 output bytes"
        );
        prediction.canonical()
    }
}

#[derive(Clone)]
pub struct Sandbox(Arc<Engine>);
impl Sandbox {
    pub fn new() -> Result<Self> {
        let mut config = Config::new();
        config
            .cranelift_nan_canonicalization(true)
            .wasm_relaxed_simd(false)
            .wasm_memory64(false)
            .wasm_multi_memory(false)
            .consume_fuel(true)
            .epoch_interruption(true);
        let engine = Arc::new(Engine::new(&config)?);
        let watcher: Weak<Engine> = Arc::downgrade(&engine);
        std::thread::Builder::new()
            .name("eidos-epoch".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(10));
                    let Some(engine) = watcher.upgrade() else {
                        break;
                    };
                    engine.increment_epoch();
                }
            })?;
        Ok(Self(engine))
    }

    pub fn author(&self, lang: Language, source: &str) -> Result<(Vec<u8>, Vec<u8>, Compiled)> {
        ensure!(source.len() <= 128 * 1024, "theory source exceeds 128 KiB");
        let (bytes, canonical, variables) = match lang {
            Language::Expr => {
                let (text, variables, generated) = expression::compile(source)?;
                (generated, text.into_bytes(), Some(variables))
            }
            Language::Wat => {
                let bytes = canonical_wasm(&wat::parse_str(source)?)?;
                (bytes.clone(), bytes, None)
            }
            Language::Rust => {
                let target = std::process::Command::new("rustc")
                    .args([
                        "--print",
                        "target-libdir",
                        "--target",
                        "wasm32-unknown-unknown",
                    ])
                    .output()
                    .ok()
                    .filter(|out| out.status.success())
                    .and_then(|out| String::from_utf8(out.stdout).ok());
                if !target.is_some_and(|path| std::path::Path::new(path.trim()).is_dir()) {
                    bail!(
                        "Rust WASM target unavailable. Run rustup target add wasm32-unknown-unknown or submit expr/WAT"
                    );
                }
                bail!(
                    "Rust source compiler hook is reserved. Compile with wasm32-unknown-unknown and submit ABI v1 WAT"
                );
            }
        };
        let compiled = self.load(lang, source, &bytes, variables)?;
        Ok((bytes, canonical, compiled))
    }

    pub fn restore(&self, lang: Language, source: &str, bytes: &[u8]) -> Result<Compiled> {
        self.load(lang, source, bytes, None)
    }

    fn load(
        &self,
        lang: Language,
        source: &str,
        bytes: &[u8],
        variables: Option<Vec<String>>,
    ) -> Result<Compiled> {
        ensure!(bytes.len() <= 512 * 1024, "WASM module exceeds 512 KiB");
        let variables = match (lang, variables) {
            (Language::Expr, None) => Some(expression::compile(source)?.1),
            (_, variables) => variables,
        };
        let module = Module::new(&self.0, bytes)?;
        ensure!(module.imports().len() == 0, "WASM imports are forbidden");
        for (name, params, results) in [
            (
                "alloc",
                vec![wasmtime::ValType::I32],
                vec![wasmtime::ValType::I32],
            ),
            (
                "predict",
                vec![wasmtime::ValType::I32, wasmtime::ValType::I32],
                vec![wasmtime::ValType::I64],
            ),
        ] {
            let Some(wasmtime::ExternType::Func(function)) = module.get_export(name) else {
                bail!("missing ABI v1 function {name}")
            };
            ensure!(
                function
                    .params()
                    .zip(&params)
                    .all(|(a, b)| wasmtime::ValType::eq(&a, b))
                    && function.params().len() == params.len()
                    && function
                        .results()
                        .zip(&results)
                        .all(|(a, b)| wasmtime::ValType::eq(&a, b))
                    && function.results().len() == results.len(),
                "invalid ABI v1 signature for {name}"
            );
        }
        let Some(wasmtime::ExternType::Memory(memory)) = module.get_export("memory") else {
            bail!("missing ABI v1 memory export")
        };
        ensure!(
            !memory.is_shared() && memory.minimum() <= 256,
            "invalid ABI v1 memory"
        );
        Ok(Compiled { module, variables })
    }
}

fn canonical_wasm(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut normalized = bytes[..8].to_vec();
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        if let Some((id, range)) = payload?.as_section()
            && id != 0
        {
            let section = &bytes[range.start as usize..range.end as usize];
            normalized.push(id);
            let mut len = section.len();
            while len >= 128 {
                normalized.push((len as u8 & 127) | 128);
                len >>= 7;
            }
            normalized.push(len as u8);
            normalized.extend_from_slice(section);
        }
    }
    Ok(normalized)
}

pub fn literal_bytes(wasm: &[u8]) -> Result<usize> {
    use wasmparser::{Operator, Parser, Payload};
    let mut bytes = 0;
    for payload in Parser::new(0).parse_all(wasm) {
        match payload? {
            Payload::DataSection(reader) => {
                for item in reader {
                    bytes += item?.data.len();
                }
            }
            Payload::CodeSectionEntry(body) => {
                for op in body.get_operators_reader()? {
                    bytes += match op? {
                        Operator::I32Const { .. } | Operator::F32Const { .. } => 4,
                        Operator::I64Const { .. } | Operator::F64Const { .. } => 8,
                        Operator::V128Const { .. } => 16,
                        _ => 0,
                    };
                }
            }
            _ => {}
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eidos_core::ir::{Value, input};

    #[test]
    fn expression_compiles_to_deterministic_piecewise_wasm() -> Result<()> {
        let sandbox = Sandbox::new()?;
        let (_, _, theory) = sandbox.author(Language::Expr, "(if (< x 0) (abs x) (* x 2))")?;
        assert_eq!(
            theory.predict(&input(-2.0))?,
            Prediction::Point(Value::Float(2.0))
        );
        assert_eq!(
            theory.predict(&input(2.0))?,
            Prediction::Point(Value::Float(4.0))
        );
        Ok(())
    }

    #[test]
    fn wat_instances_have_fresh_globals_and_memory() -> Result<()> {
        let sandbox = Sandbox::new()?;
        let source = r#"(module (memory (export "memory") 1)
            (global $count (mut i32) (i32.const 0))
            (data (i32.const 0) "\81\a5point\00")
            (func (export "alloc") (param i32) (result i32) (i32.const 64))
            (func (export "predict") (param i32 i32) (result i64)
               (global.set $count (i32.add (global.get $count) (i32.const 1)))
               (i32.store8 (i32.const 7) (global.get $count))
               (i64.const 8)))"#;
        let (_, _, compiled) = sandbox.author(Language::Wat, source)?;
        for _ in 0..3 {
            assert_eq!(
                compiled.predict(&input(0.0))?,
                Prediction::Point(Value::Int(1))
            );
        }
        Ok(())
    }

    #[test]
    fn enforces_import_memory_and_fuel_limits() -> Result<()> {
        let sandbox = Sandbox::new()?;
        let module = |prefix, body| {
            format!(
                r#"(module {prefix}
            (memory (export "memory") 1)
            (func (export "alloc") (param i32) (result i32) (i32.const 64))
            (func (export "predict") (param i32 i32) (result i64) {body}))"#
            )
        };
        assert!(
            sandbox
                .author(
                    Language::Wat,
                    &module(r#"(import "host" "clock" (func))"#, "(i64.const 0)")
                )
                .is_err()
        );
        for body in [
            "(loop $spin (br $spin)) (i64.const 0)",
            "(drop (memory.grow (i32.const 256))) (i64.const 0)",
        ] {
            let (_, _, compiled) = sandbox.author(Language::Wat, &module("", body))?;
            assert!(compiled.predict(&input(0.0)).is_err());
        }
        Ok(())
    }
}
