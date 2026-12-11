#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use arrow::array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::ScalarValue;
use datafusion::common::config::ConfigOptions;
use datafusion::functions::core::nullif;
use datafusion::logical_expr::Operator;
use datafusion::physical_expr::expressions::{
    BinaryExpr, CaseExpr, Column, IsNullExpr, Literal, NotExpr,
};
use datafusion::physical_expr::{PhysicalExpr, ScalarFunctionExpr};
use datafusion_tpde_jit::CodegenMode;
use datafusion_tpde_jit::exec::project_batch;
use datafusion_tpde_jit::lower::lower_projection;
use proptest::prelude::*;
use std::sync::Arc;
use tpde_aarch64::CompiledKernel;

type Expr = Arc<dyn PhysicalExpr>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn option<T>(&mut self, density: u64, f: impl FnOnce(u64) -> T) -> Option<T> {
        let value = self.next();
        (self.next() % 100 >= density).then(|| f(value))
    }
}

fn col(name: &str, i: usize) -> Expr {
    Arc::new(Column::new(name, i))
}

fn literal(value: ScalarValue) -> Expr {
    Arc::new(Literal::new(value))
}

fn bin(a: Expr, op: Operator, b: Expr) -> Expr {
    Arc::new(BinaryExpr::new(a, op, b))
}

fn select(test: Expr, yes: Expr, no: Expr) -> Expr {
    Arc::new(CaseExpr::try_new(None, vec![(test, yes)], Some(no)).unwrap())
}

fn null_if(a: Expr, b: Expr, schema: &Schema) -> Expr {
    Arc::new(
        ScalarFunctionExpr::try_new(nullif(), vec![a, b], schema, Arc::new(ConfigOptions::new()))
            .unwrap(),
    )
}

fn arb_float(bits: u64) -> f64 {
    match bits % 17 {
        0 => 0.0,
        1 => -0.0,
        2 => f64::from_bits(0x7ff8_0000_0000_0000 | (bits & 0xff)),
        3 => f64::from_bits(0xfff8_0000_0000_0000 | (bits & 0xff)),
        4 => f64::INFINITY,
        5 => f64::NEG_INFINITY,
        _ => (bits as i16) as f64 * 0.03125,
    }
}

fn float_expr(rng: &mut Rng, depth: u8, schema: &Schema) -> Expr {
    let choice = rng.next();
    if depth == 0 {
        return match choice % 4 {
            0 => col("a", 0),
            1 => col("b", 1),
            2 => literal(ScalarValue::Float64(Some(arb_float(choice)))),
            _ => literal(ScalarValue::Float64(None)),
        };
    }
    let d = depth - 1;
    let a = float_expr(rng, d, schema);
    let b = float_expr(rng, (choice % u64::from(depth)) as u8, schema);
    match choice % 7 {
        0 => select(bool_expr(rng, d.min(4), schema), a, b),
        1 => null_if(a, b, schema),
        2 => bin(
            a,
            Operator::Divide,
            null_if(b, literal(ScalarValue::Float64(Some(0.0))), schema),
        ),
        i => bin(
            a,
            [
                Operator::Plus,
                Operator::Minus,
                Operator::Multiply,
                Operator::Divide,
            ][(i - 3) as usize],
            b,
        ),
    }
}

fn int_expr(rng: &mut Rng, depth: u8, schema: &Schema, scalar_ops: bool) -> Expr {
    let choice = rng.next();
    if depth == 0 {
        return match choice % 4 {
            0 => col("i", 2),
            1 => col("j", 3),
            2 => literal(ScalarValue::Int64(Some(choice as i64))),
            _ => literal(ScalarValue::Int64(None)),
        };
    }
    let a = int_expr(rng, depth - 1, schema, scalar_ops);
    let b = int_expr(rng, (choice % u64::from(depth)) as u8, schema, scalar_ops);
    match choice % 6 {
        0 => select(col("p", 4), a, b),
        1 => null_if(a, b, schema),
        2 if scalar_ops => bin(a, Operator::Multiply, b),
        3 if scalar_ops => bin(
            literal(ScalarValue::Int64(Some(70))),
            Operator::Divide,
            null_if(b, literal(ScalarValue::Int64(Some(0))), schema),
        ),
        4 => bin(a, Operator::Plus, b),
        _ => bin(a, Operator::Minus, b),
    }
}

fn bool_expr(rng: &mut Rng, depth: u8, schema: &Schema) -> Expr {
    let choice = rng.next();
    if depth == 0 {
        return match choice % 5 {
            0 => col("p", 4),
            1 => col("q", 5),
            2 => literal(ScalarValue::Boolean(None)),
            _ => literal(ScalarValue::Boolean(Some(choice & 1 == 0))),
        };
    }
    let d = depth - 1;
    match choice % 8 {
        0 => Arc::new(NotExpr::new(bool_expr(rng, d, schema))),
        1 => Arc::new(IsNullExpr::new(float_expr(rng, d.min(2), schema))),
        2 => bin(
            bool_expr(rng, d, schema),
            Operator::And,
            bool_expr(rng, d / 2, schema),
        ),
        3 => bin(
            bool_expr(rng, d, schema),
            Operator::Or,
            bool_expr(rng, d / 2, schema),
        ),
        4 => select(
            bool_expr(rng, d / 2, schema),
            bool_expr(rng, d, schema),
            col("q", 5),
        ),
        i => {
            let op = [
                Operator::Eq,
                Operator::NotEq,
                Operator::Lt,
                Operator::LtEq,
                Operator::Gt,
                Operator::GtEq,
            ][(choice / 8 % 6) as usize];
            if i == 5 {
                bin(int_expr(rng, d.min(3), schema, false), op, col("i", 2))
            } else {
                bin(float_expr(rng, d.min(2), schema), op, col("a", 0))
            }
        }
    }
}

fn batch(rng: &mut Rng, rows: usize, offset: usize, density: u64) -> RecordBatch {
    let ints = |bits: u64| match bits % 8 {
        0 => i64::MIN,
        1 => i64::MAX,
        2 => 0,
        3 => -1,
        _ => bits as i64,
    };
    let len = rows + offset;
    let columns = [
        (
            "a",
            Arc::new(Float64Array::from_iter(
                (0..len).map(|_| rng.option(density, arb_float)),
            )) as ArrayRef,
        ),
        (
            "b",
            Arc::new(Float64Array::from_iter(
                (0..len).map(|_| rng.option(density, arb_float)),
            )),
        ),
        (
            "i",
            Arc::new(Int64Array::from_iter(
                (0..len).map(|_| rng.option(density, ints)),
            )),
        ),
        (
            "j",
            Arc::new(Int64Array::from_iter(
                (0..len).map(|_| rng.option(density, ints)),
            )),
        ),
        (
            "p",
            Arc::new(BooleanArray::from_iter(
                (0..len).map(|_| rng.option(density, |n| n & 1 != 0)),
            )),
        ),
        (
            "q",
            Arc::new(BooleanArray::from_iter(
                (0..len).map(|_| rng.option(density, |n| n & 1 != 0)),
            )),
        ),
    ];
    RecordBatch::try_from_iter(columns)
        .unwrap()
        .slice(offset, rows)
}

proptest! {
    #![proptest_config({
        let config = ProptestConfig::default();
        ProptestConfig { cases: config.cases.max(256), ..config }
    })]

    #[test]
    fn typed_trees_match_datafusion(
        seed in any::<u64>(), depth in 1..=10u8, density in 0..=99u64,
        rows in 1..=49usize, offset in 0..=31usize, wide in 0..12u8,
    ) {
        let mut rng = Rng(seed);
        let batch = batch(&mut rng, rows, offset, density);
        let input_schema = batch.schema();
        let mut expressions = vec![float_expr(&mut rng, depth, &input_schema), bool_expr(&mut rng, depth, &input_schema),
            int_expr(&mut rng, depth, &input_schema, false)];
        if wide == 0 {
            for i in 0..50 {
                expressions.push(bin(col("a", 0), Operator::Plus, literal(ScalarValue::Float64(Some(i as f64)))));
            }
        }
        let check = |expressions: &[Expr], simd_expected| -> Result<(), TestCaseError> {
            let expected: Vec<_> = expressions.iter().map(|e| e.evaluate(&batch).unwrap().into_array(rows).unwrap()).collect();
            let output_schema = Arc::new(Schema::new(expected.iter().enumerate()
                .map(|(i, a)| Field::new(format!("c{i}"), a.data_type().clone(), true)).collect::<Vec<_>>()));
            let program = lower_projection(expressions, &input_schema).unwrap();
            for mode in [CodegenMode::Branchy, CodegenMode::Branchless, CodegenMode::NeonSimd] {
                let kernel = CompiledKernel::compile(&program, mode, density != 0).unwrap();
                if simd_expected {
                    prop_assert_eq!(kernel.stats().effective_mode, mode);
                }
                let result = project_batch(&kernel, &batch, output_schema.clone()).unwrap();
                for ((expected, actual), expr) in expected.iter().zip(result.columns()).zip(expressions) {
                    for row in 0..rows {
                        prop_assert_eq!(expected.is_null(row), actual.is_null(row), "mode {:?}, row {}", mode, row);
                    }
                    if expected.data_type() == &DataType::Float64 {
                        let expected = expected.as_any().downcast_ref::<Float64Array>().unwrap();
                        let actual = actual.as_any().downcast_ref::<Float64Array>().unwrap();
                        for (e, a) in expected.iter().zip(actual) {
                            if let (Some(e), Some(a)) = (e, a) {
                                prop_assert!(e.to_bits() == a.to_bits() || (e.is_nan() && a.is_nan()), "mode {:?}: {:?} != {:?}", mode, e, a);
                            }
                        }
                    } else {
                        for row in 0..rows {
                            let inputs = || {
                                let a = batch.column(0).as_any().downcast_ref::<Float64Array>().unwrap().value(row).to_bits();
                                let b = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap().value(row).to_bits();
                                let i = batch.column(2).as_any().downcast_ref::<Int64Array>().unwrap().value(row);
                                let j = batch.column(3).as_any().downcast_ref::<Int64Array>().unwrap().value(row);
                                (a,b,i,j)
                            };
                            prop_assert_eq!(&expected.slice(row, 1), &actual.slice(row, 1), "mode {:?}, row {}, expr {}, inputs {:x?}", mode, row, expr, inputs());
                        }
                    }
                }
            }
            Ok(())
        };
        check(&expressions, true)?;
        let integer = int_expr(&mut rng, depth, &input_schema, true);
        check(&[integer], false)?;
    }
}
