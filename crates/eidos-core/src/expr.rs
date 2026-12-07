use crate::ir::Inputs;
use anyhow::{Context, Result, bail, ensure};
use egg::{
    Analysis, CostFunction, DidMerge, EGraph, Extractor, Id, Language, RecExpr, Rewrite, Runner,
    Symbol, define_language, rewrite,
};
use ordered_float::NotNan;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Expr {
    Atom(String),
    Apply(String, Vec<Expr>),
}
impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Atom(s) => f.write_str(s),
            Self::Apply(op, args) => {
                write!(f, "({op}")?;
                for arg in args {
                    write!(f, " {arg}")?;
                }
                write!(f, ")")
            }
        }
    }
}

impl Expr {
    pub fn parse(source: &str) -> Result<Self> {
        ensure!(source.len() <= 65536, "expression too long");
        let separated = source.replace('(', " ( ").replace(')', " ) ");
        fn read(tokens: &mut std::str::SplitWhitespace<'_>, depth: usize) -> Result<Expr> {
            ensure!(depth <= 128, "expression too deep");
            let token = tokens.next().context("expected expression")?;
            if token != "(" {
                ensure!(token != ")", "unexpected closing parenthesis");
                return Ok(Expr::Atom(token.into()));
            }
            let op = tokens.next().context("expected operator")?;
            ensure!(!matches!(op, "(" | ")"), "expected operator");
            let mut args = Vec::new();
            loop {
                let next = tokens.clone().next().context("unclosed expression")?;
                if next == ")" {
                    tokens.next();
                    break;
                }
                args.push(read(tokens, depth + 1)?);
            }
            Ok(Expr::Apply(op.into(), args))
        }
        let mut tokens = separated.split_whitespace();
        let expr = read(&mut tokens, 0)?;
        ensure!(tokens.next().is_none(), "trailing expression input");
        Ok(expr)
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Atom(s) => ensure!(
                s.parse::<f64>().map_or(true, f64::is_finite),
                "nonfinite constant"
            ),
            Self::Apply(op, args) => {
                let ok = match op.as_str() {
                    "+" | "*" => args.len() >= 2,
                    "-" => (1..=2).contains(&args.len()),
                    "/" | "^" | "min" | "max" | "<" | "<=" | ">" | ">=" | "=" => args.len() == 2,
                    "sin" | "cos" | "exp" | "log" | "abs" | "not" => args.len() == 1,
                    "if" => args.len() == 3,
                    "and" | "or" => !args.is_empty(),
                    "call" => {
                        matches!(args.first(), Some(Self::Atom(name)) if name.starts_with('@') && name.len() > 1)
                    }
                    _ => false,
                };
                ensure!(ok, "invalid operator or arity: {op}");
                for arg in args {
                    arg.validate()?;
                }
            }
        }
        Ok(())
    }

    pub fn bits(&self) -> f64 {
        match self {
            Self::Atom(s) => atom_bits(s),
            Self::Apply(op, args) if op == "call" => {
                5.0 + args.iter().skip(1).map(Self::bits).sum::<f64>()
            }
            Self::Apply(op, args) => {
                operator_bits(op)
                    * (if matches!(op.as_str(), "+" | "*") {
                        args.len().saturating_sub(1).max(1)
                    } else {
                        1
                    }) as f64
                    + args.iter().map(Self::bits).sum::<f64>()
            }
        }
    }

    pub fn calls(&self) -> Vec<String> {
        let mut calls = Vec::new();
        self.visit(&mut |expr| {
            if let Self::Apply(op, args) = expr
                && op == "call"
                && let Some(Self::Atom(name)) = args.first()
            {
                calls.push(name.trim_start_matches('@').into());
            }
        });
        calls.sort();
        calls.dedup();
        calls
    }

    pub fn visit(&self, f: &mut impl FnMut(&Self)) {
        f(self);
        if let Self::Apply(_, children) = self {
            for child in children {
                child.visit(f);
            }
        }
    }

    pub fn eval(
        &self,
        inputs: &Inputs,
        call: &impl Fn(&str, &[f64]) -> Result<f64>,
    ) -> Result<f64> {
        let eval = |expr: &Self| expr.eval(inputs, call);
        let value = match self {
            Self::Atom(s) => match s.as_str() {
                "true" => 1.0,
                "false" => 0.0,
                "pi" => std::f64::consts::PI,
                "e" => std::f64::consts::E,
                _ => s
                    .parse::<f64>()
                    .ok()
                    .or_else(|| inputs.get(s).and_then(crate::ir::Value::number))
                    .with_context(|| format!("unknown numeric input {s}"))?,
            },
            Self::Apply(op, args) => match (op.as_str(), args.as_slice()) {
                ("if", [test, yes, no]) => {
                    if eval(test)? != 0.0 {
                        eval(yes)?
                    } else {
                        eval(no)?
                    }
                }
                ("and", args) => {
                    for arg in args {
                        if eval(arg)? == 0.0 {
                            return Ok(0.0);
                        }
                    }
                    1.0
                }
                ("or", args) => {
                    for arg in args {
                        if eval(arg)? != 0.0 {
                            return Ok(1.0);
                        }
                    }
                    0.0
                }
                ("call", [Self::Atom(name), rest @ ..]) if name.starts_with('@') => call(
                    &name[1..],
                    &rest.iter().map(eval).collect::<Result<Vec<_>>>()?,
                )?,
                _ => calculate(op, &args.iter().map(eval).collect::<Result<Vec<_>>>()?)?,
            },
        };
        ensure!(value.is_finite(), "nonfinite expression result");
        Ok(value)
    }

    fn binary(&self) -> Self {
        match self {
            Self::Apply(op, args) if matches!(op.as_str(), "+" | "*") && args.len() > 2 => args
                .iter()
                .map(Self::binary)
                .reduce(|a, b| Self::Apply(op.clone(), vec![a, b]))
                .expect("nonempty arguments"),
            Self::Apply(op, args) => {
                Self::Apply(op.clone(), args.iter().map(Self::binary).collect())
            }
            _ => self.clone(),
        }
    }
}

fn calculate(op: &str, a: &[f64]) -> Result<f64> {
    Ok(match (op, a) {
        ("+", a) if a.len() >= 2 => a.iter().sum(),
        ("*", a) if a.len() >= 2 => a.iter().product(),
        ("-", [x]) => -x,
        ("-", [x, y]) => x - y,
        ("/", [x, y]) => x / y,
        ("^", [x, y]) => x.powf(*y),
        ("sin", [x]) => x.sin(),
        ("cos", [x]) => x.cos(),
        ("exp", [x]) => x.exp(),
        ("log", [x]) => x.ln(),
        ("abs", [x]) => x.abs(),
        ("min", [x, y]) => x.min(*y),
        ("max", [x, y]) => x.max(*y),
        ("<", [x, y]) => u8::from(x < y).into(),
        ("<=", [x, y]) => u8::from(x <= y).into(),
        (">", [x, y]) => u8::from(x > y).into(),
        (">=", [x, y]) => u8::from(x >= y).into(),
        ("=", [x, y]) => u8::from(x == y).into(),
        ("not", [x]) => u8::from(*x == 0.0).into(),
        _ => bail!("invalid operator or arity: {op}"),
    })
}
fn atom_bits(s: &str) -> f64 {
    if let Ok(n) = s.parse::<f64>() {
        if n.fract() == 0.0 {
            3.0 + n.abs().log2().max(0.0).floor()
        } else {
            18.0
        }
    } else {
        3.0
    }
}
fn operator_bits(op: &str) -> f64 {
    match op {
        "+" | "-" | "*" => 4.0,
        "/" | "^" | "min" | "max" | "abs" => 5.0,
        "if" => 7.0,
        _ => 6.0,
    }
}

define_language! {
    pub enum Algebra {
        Num(NotNan<f64>),
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "-" = Neg(Id),
        "*" = Mul([Id; 2]),
        "/" = Div([Id; 2]),
        "^" = Pow([Id; 2]),
        "sin" = Sin(Id),
        "cos" = Cos(Id),
        "exp" = Exp(Id),
        "log" = Log(Id),
        "abs" = Abs(Id),
        Other(Symbol, Vec<Id>),
    }
}
#[derive(Default)]
pub struct Constants;
impl Analysis<Algebra> for Constants {
    type Data = Option<NotNan<f64>>;
    fn make(egraph: &EGraph<Algebra, Self>, node: &Algebra) -> Self::Data {
        if let Algebra::Num(n) = node {
            return Some(*n);
        }
        if matches!(node, Algebra::Other(_, _)) {
            return None;
        }
        let args = node
            .children()
            .iter()
            .map(|&id| egraph[id].data.map(NotNan::into_inner))
            .collect::<Option<Vec<_>>>()?;
        let value = calculate(&node.to_string(), &args).ok()?;
        if value.is_finite() {
            NotNan::new(value).ok()
        } else {
            None
        }
    }
    fn merge(&mut self, into: &mut Self::Data, from: Self::Data) -> DidMerge {
        if into.is_none() && from.is_some() {
            *into = from;
            DidMerge(true, false)
        } else {
            DidMerge(false, into.is_some() && from.is_none())
        }
    }
    fn modify(egraph: &mut EGraph<Algebra, Self>, id: Id) {
        if let Some(n) = egraph[id].data {
            let constant = egraph.add(Algebra::Num(n));
            egraph.union(id, constant);
        }
    }
}
struct Mdl;
impl CostFunction<Algebra> for Mdl {
    type Cost = f64;
    fn cost<C: FnMut(Id) -> f64>(&mut self, node: &Algebra, mut costs: C) -> f64 {
        if matches!(node, Algebra::Other(op, _) if op.as_str() == "call") {
            return 5.0
                + node
                    .children()
                    .iter()
                    .skip(1)
                    .map(|&id| costs(id))
                    .sum::<f64>();
        }
        let text = node.to_string();
        let own = if node.children().is_empty() {
            atom_bits(&text)
        } else {
            operator_bits(&text)
        };
        own + node.children().iter().map(|&id| costs(id)).sum::<f64>()
    }
}
fn rules() -> Vec<Rewrite<Algebra, Constants>> {
    vec![
        rewrite!("add-comm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        rewrite!("mul-comm"; "(* ?a ?b)" => "(* ?b ?a)"),
        rewrite!("add-assoc"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))"),
        rewrite!("mul-assoc"; "(* (* ?a ?b) ?c)" => "(* ?a (* ?b ?c))"),
        rewrite!("distribute"; "(* ?a (+ ?b ?c))" => "(+ (* ?a ?b) (* ?a ?c))"),
        rewrite!("collect"; "(+ (* ?a ?b) (* ?a ?c))" => "(* ?a (+ ?b ?c))"),
        rewrite!("add-zero"; "(+ ?a 0)" => "?a"),
        rewrite!("sub-zero"; "(- ?a 0)" => "?a"),
        rewrite!("mul-one"; "(* ?a 1)" => "?a"),
        rewrite!("mul-zero"; "(* ?a 0)" => "0"),
        rewrite!("div-one"; "(/ ?a 1)" => "?a"),
        rewrite!("pow-one"; "(^ ?a 1)" => "?a"),
        rewrite!("pow-zero"; "(^ ?a 0)" => "1"),
        rewrite!("trig"; "(+ (^ (sin ?a) 2) (^ (cos ?a) 2))" => "1"),
    ]
}

pub fn canonicalize(expressions: &[Expr]) -> Result<Vec<(usize, Expr)>> {
    let mut runner = Runner::<Algebra, Constants, ()>::default()
        .with_iter_limit(8)
        .with_node_limit(12_000)
        .with_time_limit(std::time::Duration::MAX);
    for expr in expressions {
        let expr: RecExpr<Algebra> = expr
            .binary()
            .to_string()
            .parse()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        runner = runner.with_expr(&expr);
    }
    let runner = runner.run(&rules());
    let extractor = Extractor::new(&runner.egraph, Mdl);
    runner
        .roots
        .iter()
        .map(|&root| {
            let (_, best) = extractor.find_best(root);
            Ok((
                usize::from(runner.egraph.find(root)),
                Expr::parse(&best.to_string())?,
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::input;
    #[test]
    fn parses_evaluates_and_saturates() {
        let expr = Expr::parse("(+ (* 1 x) (+ 2 3))").unwrap();
        assert_eq!(
            expr.eval(&input(6.0), &|_, _| unreachable!()).unwrap(),
            11.0
        );
        let forms = canonicalize(&[expr, Expr::parse("(+ 5 x)").unwrap()]).unwrap();
        assert_eq!(forms[0].0, forms[1].0);
        assert_eq!(forms[0].1, forms[1].1);
        assert!(Expr::parse("(+ 1 2))").is_err());
        assert_eq!(
            Expr::parse("(if 0 (/ 1 0) 7)")
                .unwrap()
                .eval(&input(0.0), &|_, _| unreachable!())
                .unwrap(),
            7.0
        );
    }
}
