use crate::ir::{Binary, Op, Program, Type, Value};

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

    /// Peak simultaneous register demand, including a node's result and operands.
    pub fn register_pressure(&self, program: &Program, simd: bool) -> [usize; 2] {
        let nodes = program.nodes();
        let mut live = [0; 2];
        let mut peak = [0; 2];
        let bank = |v: Value| usize::from(simd || nodes[v].ty == Type::F64);
        let mask = usize::from(simd);
        for (i, node) in nodes.iter().enumerate().filter(|(i, _)| self.active(*i)) {
            live[bank(i)] += 1;
            live[mask] += usize::from(self.nullable[i]);
            for j in 0..2 {
                peak[j] = peak[j].max(live[j]);
            }
            let operands = node.op.operands();
            for (j, operand) in operands.into_iter().enumerate() {
                if let Some(op) = operand
                    && self.uses[op][0] == i
                    && !operands[..j].contains(&operand)
                {
                    live[bank(op)] -= 1;
                    live[mask] -= usize::from(self.nullable[op]);
                }
            }
            if self.predicate_at == Some(i) && self.uses[i][0] == i {
                live[bank(i)] -= 1;
                live[mask] -= usize::from(self.nullable[i]);
            }
        }
        peak
    }
}
