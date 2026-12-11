use crate::ir::{Binary, Op, Program, Value};

/// Backward use chains in reverse order. Each node belongs to the row loop (loop depth one).
pub(crate) struct Analysis {
    pub uses: Vec<Vec<usize>>,
    pub nullable: Vec<bool>,
    pub predicate_at: Option<usize>,
}

impl Analysis {
    pub fn new(program: &Program, input_nulls: bool, early_filter: bool) -> Self {
        let nodes = program.nodes();
        let end = nodes.len();
        let mut uses = vec![Vec::new(); end];
        let predicate_at = program
            .predicate()
            .map(|p| if early_filter { p } else { end });
        for value in program.sink().values() {
            uses[value].push(end);
        }
        if let Some(p) = program.predicate().filter(|_| !early_filter) {
            uses[p].push(end);
        }
        for (i, node) in nodes.iter().enumerate().rev() {
            if early_filter && program.predicate() == Some(i) {
                uses[i].push(i);
            }
            if !uses[i].is_empty() {
                for v in node.op.operands().into_iter().flatten() {
                    if uses[v].last() != Some(&i) {
                        uses[v].push(i);
                    }
                }
            }
        }

        let mut nullable = Vec::with_capacity(end);
        for node in nodes {
            nullable.push(match node.op {
                Op::Input(_) => input_nulls,
                Op::Constant(value) => value.is_none(),
                Op::IsNull(_) => false,
                Op::NullIf(_, _) => true,
                Op::Binary(Binary::Div, a, _) if nodes[a].ty == crate::ir::Type::I64 => true,
                Op::Binary(_, a, b) => nullable[a] || nullable[b],
                Op::Not(a) => nullable[a],
                Op::Select(_, a, b) => nullable[a] || nullable[b],
                Op::Fma(a, b, c) => nullable[a] || nullable[b] || nullable[c],
            });
        }
        Self {
            uses,
            nullable,
            predicate_at,
        }
    }

    pub fn active(&self, v: Value) -> bool {
        !self.uses[v].is_empty()
    }
}
