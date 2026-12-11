use arrow::datatypes::{DataType, Schema};
use datafusion::common::ScalarValue;
use datafusion::functions::core::nullif::NullIfFunc;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, IsNotNullExpr, IsNullExpr, Literal, NotExpr,
};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use std::sync::Arc;
use tpde_aarch64::ir::{Binary, Builder, Op, Program, Sink, Type, Value};

pub fn lower_projection(expressions: &[Arc<dyn PhysicalExpr>], schema: &Schema) -> Option<Program> {
    let mut builder = Builder::default();
    let columns = input_columns(&mut builder, schema);
    let outputs = expressions
        .iter()
        .map(|expr| lower(&mut builder, &columns, expr))
        .collect::<Option<Vec<_>>>()?;
    Some(builder.finish(None, Sink::Project(outputs)))
}

pub(crate) fn input_columns(builder: &mut Builder, schema: &Schema) -> Vec<Option<Value>> {
    schema
        .fields()
        .iter()
        .enumerate()
        .map(|(index, field)| physical_type(field.data_type()).map(|ty| builder.input(index, ty)))
        .collect()
}

pub(crate) fn physical_type(dt: &DataType) -> Option<Type> {
    match dt {
        DataType::Int64 => Some(Type::I64),
        DataType::Float64 => Some(Type::F64),
        DataType::Boolean => Some(Type::Bool),
        DataType::Dictionary(_, dt) if dt.as_ref() == &DataType::Int64 => Some(Type::I64),
        _ => None,
    }
}

pub(crate) fn lower(
    builder: &mut Builder,
    columns: &[Option<Value>],
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<Value> {
    if let Some(col) = expr.downcast_ref::<Column>() {
        return *columns.get(col.index())?;
    }
    if let Some(lit) = expr.downcast_ref::<Literal>() {
        return Some(match lit.value() {
            ScalarValue::Boolean(value) => builder.constant(Type::Bool, value.map(u64::from)),
            ScalarValue::Int64(value) => builder.constant(Type::I64, value.map(|v| v as u64)),
            ScalarValue::Float64(value) => builder.constant(Type::F64, value.map(f64::to_bits)),
            _ => return None,
        });
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        let a = lower(builder, columns, binary.left())?;
        let b = lower(builder, columns, binary.right())?;
        let ty = builder.ty(a);
        if ty != builder.ty(b) {
            return None;
        }
        let op = comparison(*binary.op()).or_else(|| match binary.op() {
            Operator::And => Some(Binary::And),
            Operator::Or => Some(Binary::Or),
            Operator::Plus => Some(Binary::Add),
            Operator::Minus => Some(Binary::Sub),
            Operator::Multiply => Some(Binary::Mul),
            Operator::Divide if ty == Type::F64 => Some(Binary::Div),
            Operator::Divide if ty == Type::I64 && integer_division_cannot_error(builder, a, b) => {
                Some(Binary::Div)
            }
            _ => None,
        })?;
        if ty == Type::I64
            && matches!(op, Binary::Add | Binary::Sub | Binary::Mul)
            && binary.clone().with_fail_on_overflow(false) != *binary
        {
            return None;
        }
        let logic = matches!(op, Binary::And | Binary::Or);
        if (logic && ty != Type::Bool)
            || (matches!(op, Binary::Add | Binary::Sub | Binary::Mul | Binary::Div)
                && ty == Type::Bool)
        {
            return None;
        }
        return Some(builder.binary(op, a, b));
    }
    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        let a = lower(builder, columns, not.arg())?;
        return (builder.ty(a) == Type::Bool).then(|| builder.not(a));
    }
    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        let a = lower(builder, columns, is_null.arg())?;
        return Some(builder.is_null(a));
    }
    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        let a = lower(builder, columns, is_not_null.arg())?;
        let test = builder.is_null(a);
        return Some(builder.not(test));
    }
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>()
        && function.fun().inner().is::<NullIfFunc>()
        && let [a, b] = function.args()
    {
        let a = lower(builder, columns, a)?;
        let b = lower(builder, columns, b)?;
        return (builder.ty(a) == builder.ty(b)).then(|| builder.null_if(a, b));
    }
    if let Some(case) = expr.downcast_ref::<CaseExpr>() {
        let base = case
            .expr()
            .map(|e| lower(builder, columns, e))
            .transpose_option()?;
        let clauses = case.when_then_expr();
        let (_, first) = clauses.first()?;
        let first = lower(builder, columns, first)?;
        let ty = builder.ty(first);
        let mut result = match case.else_expr() {
            Some(expr) => lower(builder, columns, expr)?,
            None => builder.constant(ty, None),
        };
        for (i, (condition, then)) in clauses.iter().enumerate().rev() {
            let mut cond = lower(builder, columns, condition)?;
            if let Some(base) = base {
                if builder.ty(base) != builder.ty(cond) {
                    return None;
                }
                cond = builder.binary(Binary::BitEq, base, cond);
            }
            let yes = if i == 0 {
                first
            } else {
                lower(builder, columns, then)?
            };
            if builder.ty(cond) != Type::Bool || builder.ty(yes) != builder.ty(result) {
                return None;
            }
            result = builder.select(cond, yes, result);
        }
        return Some(result);
    }
    None
}

fn comparison(op: Operator) -> Option<Binary> {
    Some(match op {
        Operator::Eq => Binary::Eq,
        Operator::NotEq => Binary::Ne,
        Operator::Lt => Binary::Lt,
        Operator::LtEq => Binary::Le,
        Operator::Gt => Binary::Gt,
        Operator::GtEq => Binary::Ge,
        _ => return None,
    })
}

// Arrow reports integer divide errors. Only lower divisions whose eagerly evaluated
// RHS cannot be zero and whose operands cannot form MIN / -1.
fn integer_division_cannot_error(builder: &Builder, a: Value, b: Value) -> bool {
    let numerator_safe =
        matches!(builder.node(a).op, Op::Constant(bits) if bits != Some(i64::MIN as u64));
    match builder.node(b).op {
        Op::Constant(None) => true,
        Op::Constant(Some(n)) => n != 0 && (n != u64::MAX || numerator_safe),
        Op::NullIf(_, zero) => numerator_safe && builder.node(zero).op == Op::Constant(Some(0)),
        _ => false,
    }
}

trait TransposeOption<T> {
    fn transpose_option(self) -> Option<Option<T>>;
}

impl<T> TransposeOption<T> for Option<Option<T>> {
    fn transpose_option(self) -> Option<Option<T>> {
        match self {
            Some(value) => value.map(Some),
            None => Some(None),
        }
    }
}
