#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use tpde_aarch64::ir::{Aggregate, AggregateKind as A, Binary as B, Builder, Sink, Type};
use tpde_aarch64::{CodegenMode, CompiledKernel, Input, InputValues};

const MODES: [CodegenMode; 3] = [
    CodegenMode::Branchy,
    CodegenMode::Branchless,
    CodegenMode::NeonSimd,
];

fn f64s(values: &[f64]) -> Input<'_> {
    Input {
        values: InputValues::F64(values),
        validity: None,
    }
}

fn ints(values: &[i64]) -> Input<'_> {
    Input {
        values: InputValues::I64(values),
        validity: None,
    }
}

#[test]
fn native_spill48_and_large_stack_offsets() {
    for width in [48, 2100] {
        let mut ir = Builder::default();
        let input = ir.input(0, Type::F64);
        let nodes: Vec<_> = (0..width)
            .map(|i| {
                let offset = ir.constant(Type::F64, Some((i as f64).to_bits()));
                ir.binary(B::Add, input, offset)
            })
            .collect();
        let result = nodes
            .into_iter()
            .reduce(|a, b| ir.binary(B::Add, a, b))
            .unwrap();
        let program = ir.finish(None, Sink::Project(vec![result]));
        for mode in MODES {
            let kernel = CompiledKernel::compile(&program, mode, false).unwrap();
            assert!(kernel.stats().spill_slots >= width - 30);
            let expected: Vec<_> = [-1., 0., 2.]
                .into_iter()
                .map(|v| (0..width).map(|i| v + i as f64).sum::<f64>().to_bits())
                .collect();
            let output = kernel.project(&[f64s(&[-1., 0., 2.])], 3).unwrap();
            assert_eq!(output.values[0], expected);
        }
    }
}

#[test]
fn branchy_and_predicated_filter_compact_identical_rows() {
    let mut ir = Builder::default();
    let a = ir.input(0, Type::I64);
    let b = ir.input(1, Type::Bool);
    let cutoff = ir.constant(Type::I64, Some(2));
    let greater = ir.binary(B::Gt, a, cutoff);
    let pred = ir.binary(B::And, b, greater);
    let x = ir.binary(B::Add, a, cutoff);
    let null = ir.constant(Type::I64, None);
    let projected = ir.select(b, x, null);
    let prog = ir.finish(Some(pred), Sink::Project(vec![projected, b]));
    let inputs = [
        ints(&[0, 8, 7, 2, 9, -3, i64::MAX, 17, 18]),
        Input {
            values: InputValues::Bool {
                bytes: &[0b1110_1000, 0b1111],
                offset: 3,
            },
            validity: Some((&[0b0011_1111, 0b0111], 3)),
        },
    ];
    for mode in MODES {
        let kernel = CompiledKernel::compile(&prog, mode, true).unwrap();
        let out = kernel.project(&inputs, 9).unwrap();
        assert_eq!(out.len, 3);
        assert_eq!(out.values[0], [9, i64::MIN as u64 + 1, 19]);
        assert_eq!(out.values[1], [u64::MAX; 3]);
        assert_eq!(out.validity, [Some(vec![7]), Some(vec![7])]);
    }
}

#[test]
fn global_and_grouped_accumulators_handle_growth_and_nulls() {
    for mode in MODES {
        for keys in [0, 1, 2] {
            let mut ir = Builder::default();
            let a = ir.input(0, Type::I64);
            let b = ir.input(1, Type::I64);
            let x = ir.input(2, Type::F64);
            let y = ir.input(3, Type::I64);
            let lo = ir.constant(Type::I64, Some(0));
            let pred = ir.binary(B::Ge, a, lo);
            let prog = ir.finish(
                Some(pred),
                Sink::Aggregate {
                    keys: [a, b][..keys].to_vec(),
                    aggregates: [
                        (A::Sum, x),
                        (A::Count, x),
                        (A::Avg, x),
                        (A::Min, y),
                        (A::Max, x),
                    ]
                    .map(|(kind, value)| Aggregate { kind, value })
                    .to_vec(),
                },
            );
            let kernel = CompiledKernel::compile(&prog, mode, true).unwrap();
            let mut table = kernel.aggregate_table().unwrap();
            for start in [0, 20, 100, 20] {
                let a: Vec<_> = (start..start + 19).collect();
                let b = vec![2; a.len()];
                let x = vec![2.5; a.len()];
                let y: Vec<_> = a.iter().map(|i| -i - start).collect();
                let mask = [0b1111_1110, 255, 255];
                kernel
                    .aggregate(
                        &[
                            ints(&a),
                            ints(&b),
                            Input {
                                values: InputValues::F64(&x),
                                validity: Some((&mask, 0)),
                            },
                            ints(&y),
                        ],
                        a.len(),
                        &mut table,
                    )
                    .unwrap();
            }
            let rows: Vec<_> = table.rows().collect();
            if keys == 0 {
                assert_eq!(
                    &rows[0][..10],
                    &[
                        72,
                        180f64.to_bits(),
                        72,
                        0,
                        72,
                        180f64.to_bits(),
                        76,
                        (-218i64) as u64,
                        72,
                        2.5f64.to_bits()
                    ]
                );
            } else {
                assert_eq!(rows.len(), 57);
                let group = rows.iter().find(|row| row[1] == 23).unwrap();
                assert_eq!(
                    &group[4..14],
                    &[
                        2,
                        5f64.to_bits(),
                        2,
                        0,
                        2,
                        5f64.to_bits(),
                        2,
                        (-43i64) as u64,
                        2,
                        2.5f64.to_bits()
                    ]
                );
                assert_eq!(rows.iter().find(|row| row[1] == 20).unwrap()[4], 0);
            }
        }
    }
}

#[test]
fn integer_divide_and_multiply_use_defined_scalar_instructions() {
    let mut ir = Builder::default();
    let a = ir.input(0, Type::I64);
    let b = ir.input(1, Type::I64);
    let product = ir.binary(B::Mul, a, b);
    let quotient = ir.binary(B::Div, a, b);
    let program = ir.finish(None, Sink::Project(vec![product, quotient]));
    let kernel = CompiledKernel::compile(&program, CodegenMode::NeonSimd, false).unwrap();
    assert_eq!(kernel.stats().effective_mode, CodegenMode::Branchless);
    let out = kernel
        .project(
            &[ints(&[9, 12, i64::MIN, i64::MAX]), ints(&[-2, 0, -1, 2])],
            4,
        )
        .unwrap();
    assert_eq!(
        out.values[0],
        [(-18i64) as u64, 0, i64::MIN as u64, (-2i64) as u64]
    );
    assert_eq!(out.validity[1], Some(vec![0b1001]));
    assert_eq!(out.values[1][0] as i64, -4);
    assert_eq!(out.values[1][3] as i64, i64::MAX / 2);
}

#[test]
fn empty_batches_and_concurrent_calls() {
    let mut builder = Builder::default();
    let a = builder.input(0, Type::F64);
    let program = builder.finish(None, Sink::Project(vec![a]));
    let kernel = CompiledKernel::compile(&program, CodegenMode::NeonSimd, false).unwrap();
    assert_eq!(kernel.project(&[f64s(&[])], 0).unwrap().len, 0);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                assert_eq!(
                    kernel.project(&[f64s(&[1., 2., 3.])], 3).unwrap().values[0][2],
                    3f64.to_bits()
                );
                let other =
                    CompiledKernel::compile(&program, CodegenMode::Branchless, false).unwrap();
                assert_eq!(
                    other.project(&[f64s(&[1.])], 1).unwrap().values[0],
                    [1f64.to_bits()]
                );
            });
        }
    });
}

#[test]
fn fused_multiply_add_keeps_a_single_rounding_and_handles_the_tail() {
    let mut ir = Builder::default();
    let a = ir.input(0, Type::F64);
    let b = ir.input(1, Type::F64);
    let c = ir.input(2, Type::F64);
    let x = ir.fma(a, b, c);
    let program = ir.finish(None, Sink::Project(vec![x]));
    let a = [1.0 + f64::EPSILON, -2.3, 3.9];
    let b = [1.0 - f64::EPSILON, 5.6, 7.3];
    let c = [-1.0, 8.7, -1.1];
    let expected = [0, 1, 2].map(|i| a[i].mul_add(b[i], c[i]).to_bits());
    for mode in MODES {
        let kernel = CompiledKernel::compile(&program, mode, false).unwrap();
        assert_eq!(
            kernel
                .project(&[f64s(&a), f64s(&b), f64s(&c)], 3)
                .unwrap()
                .values[0],
            expected
        );
    }
}

#[test]
fn compact_groups_reuse_state_after_hashed_and_rejected_batches() {
    let mut ir = Builder::default();
    let key0 = ir.input(0, Type::I64);
    let key1 = ir.input(1, Type::I64);
    let value = ir.input(2, Type::F64);
    let zero = ir.constant(Type::F64, Some(0f64.to_bits()));
    let pred = ir.binary(B::Gt, value, zero);
    let program = ir.finish(
        Some(pred),
        Sink::Aggregate {
            keys: vec![key0, key1],
            aggregates: vec![Aggregate {
                kind: A::Sum,
                value,
            }],
        },
    );
    for mode in MODES {
        let kernel = CompiledKernel::compile(&program, mode, false).unwrap();
        let mut groups = kernel.aggregate_table().unwrap();
        for (a, b, x) in [
            ([1, 1, 2], [0, 0, 1], [2.0, -1.0, -3.0]),
            ([9, 1, 9], [1, 0, 1], [3.0, 4.0, 5.0]),
            ([2, 1, 2], [1, 0, 1], [-1.0, 6.0, -2.0]),
        ] {
            kernel
                .aggregate(&[ints(&a), ints(&b), f64s(&x)], 3, &mut groups)
                .unwrap();
        }
        let rows = groups
            .rows()
            .map(|row| (row[1], row[2], row[4], f64::from_bits(row[5])))
            .collect::<Vec<_>>();
        assert_eq!(rows, [(1, 0, 3, 12.0), (9, 1, 2, 8.0)]);
    }
}

#[test]
fn vector_global_reduce_merges_multiple_batches_and_masks_invalid_lanes() {
    let mut ir = Builder::default();
    let v = ir.input(0, Type::F64);
    let p = ir.input(1, Type::I64);
    let zero = ir.constant(Type::I64, Some(0));
    let pred = ir.binary(B::Ne, p, zero);
    let program = ir.finish(
        Some(pred),
        Sink::Aggregate {
            keys: vec![],
            aggregates: vec![
                Aggregate {
                    kind: A::Sum,
                    value: v,
                },
                Aggregate {
                    kind: A::Count,
                    value: v,
                },
            ],
        },
    );
    let kernel = CompiledKernel::compile(&program, CodegenMode::NeonSimd, true).unwrap();
    let mut state = kernel.aggregate_table().unwrap();
    for _ in 0..2 {
        let values = Input {
            values: InputValues::F64(&[f64::NAN, f64::NAN, 2.0, 4.0, 8.0]),
            validity: Some((&[0b11101], 0)),
        };
        kernel
            .aggregate(&[values, ints(&[0, 1, 1, 0, 1])], 5, &mut state)
            .unwrap();
    }
    assert_eq!(
        &state.rows().next().unwrap()[..4],
        &[4, 20f64.to_bits(), 4, 0]
    );
}
