use anyhow::{Context, Result, bail, ensure};
use eidos_core::{
    expr::Expr,
    ir::{Inputs, Value},
};
use std::collections::{BTreeMap, BTreeSet};
use wasm_encoder::{
    BlockType, CodeSection, DataSection, ExportKind, ExportSection, Function, FunctionSection,
    Instruction as I, MemArg, MemorySection, MemoryType, Module, TypeSection, ValType,
};

fn constant(s: &str) -> Option<f64> {
    match s {
        "true" => Some(1.0),
        "false" => Some(0.0),
        "pi" => Some(std::f64::consts::PI),
        "e" => Some(std::f64::consts::E),
        _ => s.parse().ok(),
    }
}

fn normalize(expr: &mut Expr) {
    match expr {
        Expr::Atom(atom) => {
            if let Ok(value) = atom.parse::<f64>() {
                *atom = value.to_string();
            }
        }
        Expr::Apply(_, arguments) => arguments.iter_mut().for_each(normalize),
    }
}

pub fn compile(source: &str) -> Result<(String, Vec<String>, Vec<u8>)> {
    let mut expr = Expr::parse(source)?;
    normalize(&mut expr);
    let mut variables = BTreeSet::new();
    expr.visit(&mut |node| {
        if let Expr::Atom(s) = node
            && constant(s).is_none()
        {
            variables.insert(s.clone());
        }
    });
    let variables: Vec<_> = variables.into_iter().collect();
    let mut cursor = 5;
    let mut offsets = BTreeMap::new();
    for name in &variables {
        cursor += 5 + name.len() + 1;
        offsets.insert(name.as_str(), cursor);
        cursor += 8;
    }
    ensure!(
        cursor <= 32768,
        "expression input layout exceeds ABI limits"
    );
    let mut types = TypeSection::new();
    types.ty().function([ValType::I32], [ValType::I32]);
    types
        .ty()
        .function([ValType::I32, ValType::I32], [ValType::I64]);
    let mut functions = FunctionSection::new();
    functions.function(0).function(1);
    let mut memory = MemorySection::new();
    memory.memory(MemoryType {
        minimum: 1,
        maximum: Some(1),
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    let mut exports = ExportSection::new();
    exports
        .export("memory", ExportKind::Memory, 0)
        .export("alloc", ExportKind::Func, 0)
        .export("predict", ExportKind::Func, 1);

    let mut alloc = Function::new([]);
    alloc.instructions().i32_const(32).end();
    let mut predict = Function::new([(1, ValType::I64)]);
    predict
        .instructions()
        .local_get(1)
        .i32_const(cursor as i32)
        .i32_ne()
        .if_(BlockType::Empty)
        .unreachable()
        .end();
    emit(&mut predict, &expr, &offsets)?;
    predict.instructions().i64_reinterpret_f64().local_set(2);
    // MessagePack { "point": f64 }, with a big-endian floating payload.
    for byte in 0..8 {
        predict
            .instructions()
            .i32_const(8 + byte)
            .local_get(2)
            .i64_const(56 - 8 * i64::from(byte))
            .i64_shr_u()
            .i32_wrap_i64()
            .i32_store8(address(0));
    }
    predict.instructions().i64_const(16).end();
    let mut code = CodeSection::new();
    code.function(&alloc).function(&predict);
    let mut data = DataSection::new();
    data.active(
        0,
        &wasm_encoder::ConstExpr::i32_const(0),
        b"\x81\xa5point\xcb".iter().copied(),
    );
    let mut module = Module::new();
    module
        .section(&types)
        .section(&functions)
        .section(&memory)
        .section(&exports)
        .section(&code)
        .section(&data);
    Ok((expr.to_string(), variables, module.finish()))
}

fn address(offset: usize) -> MemArg {
    MemArg {
        offset: offset as u64,
        align: 0,
        target: Default::default(),
        ordering: None,
    }
}
fn truth(function: &mut Function) {
    function.instructions().f64_const(0.0.into()).f64_ne();
}

fn emit(function: &mut Function, expr: &Expr, offsets: &BTreeMap<&str, usize>) -> Result<()> {
    let (op, args) = match expr {
        Expr::Atom(atom) => {
            if let Some(value) = constant(atom) {
                ensure!(value.is_finite(), "nonfinite literal");
                function.instructions().f64_const(value.into());
            } else {
                let offset = offsets[atom.as_str()];
                for i in 0..8 {
                    function
                        .instructions()
                        .local_get(0)
                        .i64_load8_u(address(offset + i))
                        .i64_const(56 - 8 * i as i64)
                        .i64_shl();
                    if i != 0 {
                        function.instruction(&I::I64Or);
                    }
                }
                function.instruction(&I::F64ReinterpretI64);
            }
            return Ok(());
        }
        Expr::Apply(op, args) => (op.as_str(), args.as_slice()),
    };
    let result = BlockType::Result(ValType::F64);
    match (op, args) {
        ("if", [test, yes, no]) => {
            emit(function, test, offsets)?;
            truth(function);
            function.instruction(&I::If(result));
            emit(function, yes, offsets)?;
            function.instruction(&I::Else);
            emit(function, no, offsets)?;
            function.instruction(&I::End);
            return Ok(());
        }
        ("and" | "or", args) => {
            for arg in args {
                emit(function, arg, offsets)?;
                truth(function);
                if op == "or" {
                    function.instruction(&I::I32Eqz);
                }
                function.instruction(&I::If(result));
            }
            function.instruction(&I::F64Const((u8::from(op == "and") as f64).into()));
            for _ in args {
                function
                    .instruction(&I::Else)
                    .instruction(&I::F64Const((u8::from(op == "or") as f64).into()))
                    .instruction(&I::End);
            }
            return Ok(());
        }
        ("not", [arg]) => {
            emit(function, arg, offsets)?;
            truth(function);
            function.instructions().i32_eqz().f64_convert_i32_u();
            return Ok(());
        }
        _ => {}
    }
    let operation = match (op, args.len()) {
        ("+", _) => I::F64Add,
        ("*", _) => I::F64Mul,
        ("-", 1) => I::F64Neg,
        ("-", _) => I::F64Sub,
        ("/", _) => I::F64Div,
        ("abs", _) => I::F64Abs,
        ("min", _) => I::F64Min,
        ("max", _) => I::F64Max,
        ("<", _) => I::F64Lt,
        ("<=", _) => I::F64Le,
        (">", _) => I::F64Gt,
        (">=", _) => I::F64Ge,
        ("=", _) => I::F64Eq,
        _ => bail!("unsupported WASM expression operator {op}; use WAT for this operator"),
    };
    emit(function, &args[0], offsets)?;
    if args.len() == 1 {
        function.instruction(&operation);
    }
    for arg in &args[1..] {
        emit(function, arg, offsets)?;
        function.instruction(&operation);
    }
    if matches!(op, "<" | "<=" | ">" | ">=" | "=") {
        function.instruction(&I::F64ConvertI32U);
    }
    Ok(())
}

pub fn encode_inputs(variables: &[String], inputs: &Inputs) -> Result<Vec<u8>> {
    let mut bytes = vec![0xdf];
    bytes.extend((variables.len() as u32).to_be_bytes());
    for name in variables {
        let value = inputs
            .get(name)
            .and_then(Value::number)
            .with_context(|| format!("missing or nonnumeric expression input {name}"))?;
        bytes.push(0xdb);
        bytes.extend((name.len() as u32).to_be_bytes());
        bytes.extend(name.as_bytes());
        bytes.push(0xcb);
        bytes.extend(value.to_be_bytes());
    }
    Ok(bytes)
}
