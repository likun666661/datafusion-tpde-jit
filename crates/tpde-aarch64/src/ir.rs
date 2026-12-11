//! SSA for the body of an implicit counted row loop. Every operand dominates its use.
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    I64,
    F64,
    Bool,
}

pub type Value = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    BitEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    Input(usize),
    Constant(Option<u64>),
    Binary(Binary, Value, Value),
    Not(Value),
    IsNull(Value),
    NullIf(Value, Value),
    Select(Value, Value, Value),
    Fma(Value, Value, Value),
}

impl Op {
    fn remap(self, ids: &[Value]) -> Self {
        match self {
            Self::Binary(op, a, b) => Self::Binary(op, ids[a], ids[b]),
            Self::Not(a) => Self::Not(ids[a]),
            Self::IsNull(a) => Self::IsNull(ids[a]),
            Self::NullIf(a, b) => Self::NullIf(ids[a], ids[b]),
            Self::Select(a, b, c) => Self::Select(ids[a], ids[b], ids[c]),
            Self::Fma(a, b, c) => Self::Fma(ids[a], ids[b], ids[c]),
            input => input,
        }
    }

    pub(crate) fn operands(self) -> [Option<Value>; 3] {
        match self {
            Self::Input(_) | Self::Constant(_) => [None; 3],
            Self::Not(a) | Self::IsNull(a) => [Some(a), None, None],
            Self::Binary(_, a, b) | Self::NullIf(a, b) => [Some(a), Some(b), None],
            Self::Select(a, b, c) | Self::Fma(a, b, c) => [Some(a), Some(b), Some(c)],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Node {
    pub ty: Type,
    pub op: Op,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AggregateKind {
    Sum,
    Count,
    Avg,
    Min,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Aggregate {
    pub kind: AggregateKind,
    pub value: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Sink {
    Project(Vec<Value>),
    Aggregate {
        keys: Vec<Value>,
        aggregates: Vec<Aggregate>,
    },
}

impl Sink {
    pub(crate) fn values(&self) -> Vec<Value> {
        match self {
            Self::Project(values) => values.clone(),
            Self::Aggregate { keys, aggregates } => keys
                .iter()
                .copied()
                .chain(aggregates.iter().map(|a| a.value))
                .collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Program {
    pub(crate) nodes: Vec<Node>,
    pub(crate) predicate: Option<Value>,
    pub(crate) sink: Sink,
}

impl Program {
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn predicate(&self) -> Option<Value> {
        self.predicate
    }

    pub fn sink(&self) -> &Sink {
        &self.sink
    }

    pub fn expression_ops(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| !matches!(n.op, Op::Input(_) | Op::Constant(_)))
            .count()
    }
}

#[derive(Default)]
pub struct Builder {
    nodes: Vec<Node>,
    seen: HashMap<Node, Value>,
}

impl Builder {
    pub fn ty(&self, value: Value) -> Type {
        self.nodes[value].ty
    }

    pub fn node(&self, value: Value) -> Node {
        self.nodes[value]
    }

    pub fn input(&mut self, index: usize, ty: Type) -> Value {
        self.insert(Node {
            ty,
            op: Op::Input(index),
        })
    }

    pub fn constant(&mut self, ty: Type, bits: Option<u64>) -> Value {
        let bits = if ty == Type::Bool {
            bits.map(|b| if b == 0 { 0 } else { u64::MAX })
        } else {
            bits
        };
        self.insert(Node {
            ty,
            op: Op::Constant(bits),
        })
    }

    pub fn binary(&mut self, op: Binary, a: Value, b: Value) -> Value {
        assert_eq!(self.ty(a), self.ty(b));
        let ty = self.ty(a);
        let result = match op {
            Binary::Add | Binary::Sub | Binary::Mul | Binary::Div => {
                assert_ne!(ty, Type::Bool);
                ty
            }
            Binary::And | Binary::Or => {
                assert_eq!(ty, Type::Bool);
                Type::Bool
            }
            _ => Type::Bool,
        };
        if let (Op::Constant(a), Op::Constant(b)) = (self.node(a).op, self.node(b).op) {
            return self.constant(result, fold(op, ty, a, b));
        }
        self.insert(Node {
            ty: result,
            op: Op::Binary(op, a, b),
        })
    }

    pub fn not(&mut self, a: Value) -> Value {
        assert_eq!(self.ty(a), Type::Bool);
        self.insert(Node {
            ty: Type::Bool,
            op: Op::Not(a),
        })
    }

    pub fn is_null(&mut self, a: Value) -> Value {
        self.insert(Node {
            ty: Type::Bool,
            op: Op::IsNull(a),
        })
    }

    pub fn null_if(&mut self, a: Value, b: Value) -> Value {
        assert_eq!(self.ty(a), self.ty(b));
        self.insert(Node {
            ty: self.ty(a),
            op: Op::NullIf(a, b),
        })
    }

    /// Explicit IEEE fused multiply-add. Ordinary SQL MUL followed by ADD keeps both roundings.
    pub fn fma(&mut self, a: Value, b: Value, c: Value) -> Value {
        assert!([a, b, c].into_iter().all(|v| self.ty(v) == Type::F64));
        self.insert(Node {
            ty: Type::F64,
            op: Op::Fma(a, b, c),
        })
    }

    pub fn select(&mut self, cond: Value, yes: Value, no: Value) -> Value {
        assert_eq!(self.ty(cond), Type::Bool);
        assert_eq!(self.ty(yes), self.ty(no));
        if let Op::Constant(value) = self.node(cond).op {
            return if value.is_some_and(|b| b != 0) {
                yes
            } else {
                no
            };
        }
        self.insert(Node {
            ty: self.ty(yes),
            op: Op::Select(cond, yes, no),
        })
    }

    pub fn finish(self, predicate: Option<Value>, mut sink: Sink) -> Program {
        if let Some(value) = predicate {
            assert_eq!(self.ty(value), Type::Bool);
        }
        for value in sink.values() {
            assert!(value < self.nodes.len());
        }
        let mut live = vec![false; self.nodes.len()];
        for value in sink.values().into_iter().chain(predicate) {
            live[value] = true;
        }
        for (i, node) in self.nodes.iter().enumerate().rev() {
            if live[i] {
                for operand in node.op.operands().into_iter().flatten() {
                    live[operand] = true;
                }
            }
        }
        let mut ids = vec![0; self.nodes.len()];
        let mut nodes = Vec::new();
        for (i, mut node) in self.nodes.into_iter().enumerate() {
            if live[i] {
                ids[i] = nodes.len();
                node.op = node.op.remap(&ids);
                nodes.push(node);
            }
        }
        match &mut sink {
            Sink::Project(values) => values.iter_mut().for_each(|v| *v = ids[*v]),
            Sink::Aggregate { keys, aggregates } => {
                keys.iter_mut().for_each(|v| *v = ids[*v]);
                aggregates.iter_mut().for_each(|a| a.value = ids[a.value]);
            }
        }
        Program {
            nodes,
            predicate: predicate.map(|v| ids[v]),
            sink,
        }
    }

    fn insert(&mut self, node: Node) -> Value {
        *self.seen.entry(node).or_insert_with(|| {
            let id = self.nodes.len();
            self.nodes.push(node);
            id
        })
    }
}

fn fold(op: Binary, ty: Type, a: Option<u64>, b: Option<u64>) -> Option<u64> {
    use Binary::*;
    match op {
        And if a == Some(0) || b == Some(0) => return Some(0),
        Or if a == Some(u64::MAX) || b == Some(u64::MAX) => return Some(u64::MAX),
        _ => {}
    }
    let (a, b) = (a?, b?);
    let (x, y) = (a as i64, b as i64);
    let (f, g) = (f64::from_bits(a), f64::from_bits(b));
    let order = match ty {
        Type::F64 if op == BitEq => f.total_cmp(&g),
        Type::F64 => (if f == 0.0 { 0.0 } else { f }).total_cmp(&(if g == 0.0 { 0.0 } else { g })),
        Type::Bool => a.cmp(&b),
        Type::I64 => x.cmp(&y),
    };
    let bits = match op {
        Add if ty == Type::F64 => (f + g).to_bits(),
        Sub if ty == Type::F64 => (f - g).to_bits(),
        Mul if ty == Type::F64 => (f * g).to_bits(),
        Div if ty == Type::F64 => (f / g).to_bits(),
        Add => x.wrapping_add(y) as u64,
        Sub => x.wrapping_sub(y) as u64,
        Mul => x.wrapping_mul(y) as u64,
        Div => x.checked_div(y)? as u64,
        And => a & b,
        Or => a | b,
        cmp => 0u64.wrapping_sub(u64::from(match cmp {
            Eq | BitEq => order.is_eq(),
            Ne => order.is_ne(),
            Lt => order.is_lt(),
            Le => order.is_le(),
            Gt => order.is_gt(),
            Ge => order.is_ge(),
            _ => unreachable!(),
        })),
    };
    Some(bits)
}
