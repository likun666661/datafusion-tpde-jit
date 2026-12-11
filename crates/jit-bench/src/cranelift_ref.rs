use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, BlockArg, InstBuilder, MemFlagsData, UserFuncName, Value, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};
use std::mem::{offset_of, size_of};
use tpde_aarch64::CompiledKernel;
use tpde_aarch64::abi::{Args, DIRECT_SIZE, HASH_MULTIPLIER, RESIZE_FLAG, RawInput, RawOutput};
use tpde_aarch64::ir::{Aggregate, AggregateKind, Binary, Node, Op, Program, Sink, Type};

use crate::Result;

pub struct CraneliftKernel {
    kernel: CompiledKernel,
    module: Option<JITModule>,
}

impl Drop for CraneliftKernel {
    fn drop(&mut self) {
        // No borrowed kernel can outlive its CraneliftKernel owner.
        unsafe { self.module.take().unwrap().free_memory() };
    }
}

impl CraneliftKernel {
    pub fn kernel(&self) -> &CompiledKernel {
        &self.kernel
    }

    pub fn compile(program: &Program, nullable: bool) -> Result<Self> {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed")?;
        flags.set("use_colocated_libcalls", "false")?;
        let isa = cranelift_native::builder()?.finish(settings::Flags::new(flags))?;
        let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
        let mut ctx = module.make_context();
        ctx.func.signature.params.push(AbiParam::new(types::I64));
        ctx.func.signature.returns.push(AbiParam::new(types::I64));
        let id = module.declare_function("row_kernel", Linkage::Local, &ctx.func.signature)?;
        ctx.func.name = UserFuncName::user(0, id.as_u32());
        let mut functions = FunctionBuilderContext::new();
        let function = FunctionBuilder::new(&mut ctx.func, &mut functions);
        emit(function, program, nullable, module.target_config());
        module.define_function(id, &mut ctx)?;
        let bytes = ctx.compiled_code().unwrap().code_buffer().len();
        module.finalize_definitions()?;
        let entry = unsafe {
            std::mem::transmute::<*const u8, unsafe extern "C" fn(*const Args) -> usize>(
                module.get_finalized_function(id),
            )
        };
        let kernel =
            unsafe { CompiledKernel::from_external_entry(program, nullable, entry, bytes)? };
        Ok(Self {
            kernel,
            module: Some(module),
        })
    }
}

const I: cranelift_codegen::ir::Type = types::I64;
const F: cranelift_codegen::ir::Type = types::F64;

#[derive(Clone, Copy)]
struct Cell {
    value: Value,
    valid: Option<Value>,
}

struct Emitter<'a> {
    b: FunctionBuilder<'a>,
    input: Value,
    zero: Value,
    one: Value,
    row: Value,
    nullable: bool,
    cells: Vec<Cell>,
}

fn emit(
    mut b: FunctionBuilder<'_>,
    program: &Program,
    nullable: bool,
    config: cranelift_codegen::isa::TargetFrontendConfig,
) {
    let entry = b.create_block();
    let head = b.create_block();
    let body = b.create_block();
    let work = b.create_block();
    let next = b.create_block();
    let exit = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.append_block_param(head, I);
    b.switch_to_block(entry);
    let args = b.block_params(entry)[0];
    let input = load(&mut b, I, args, offset_of!(Args, inputs));
    let len = load(&mut b, I, args, offset_of!(Args, len));
    let output = load(&mut b, I, args, offset_of!(Args, outputs));
    let state = load(&mut b, I, args, offset_of!(Args, state));
    let mask = load(&mut b, I, args, offset_of!(Args, mask));
    let shift = load(&mut b, I, args, offset_of!(Args, shift));
    let start = load(&mut b, I, args, offset_of!(Args, start));
    let max_inserts = load(&mut b, I, args, offset_of!(Args, max_inserts));
    let zero = b.ins().iconst(I, 0);
    let one = b.ins().iconst(I, 1);
    let produced = b.declare_var(I);
    b.def_var(produced, zero);
    let globals = if let Sink::Aggregate { keys, aggregates } = program.sink()
        && keys.is_empty()
    {
        aggregates
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let ty = value_type(program.nodes()[a.value].ty);
                let count = b.declare_var(I);
                let current = b.declare_var(ty);
                let c = load(&mut b, I, state, i * 16);
                let v = load(&mut b, ty, state, i * 16 + 8);
                b.def_var(count, c);
                b.def_var(current, v);
                (count, current)
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    b.ins().jump(head, &[BlockArg::Value(start)]);
    b.switch_to_block(head);
    let row = b.block_params(head)[0];
    let remaining = b.ins().icmp(IntCC::UnsignedLessThan, row, len);
    b.ins().brif(remaining, body, &[], exit, &[]);
    b.switch_to_block(body);
    let mut e = Emitter {
        b,
        input,
        zero,
        one,
        row,
        nullable,
        cells: Vec::with_capacity(program.nodes().len()),
    };
    for &node in program.nodes() {
        let cell = e.node(node);
        e.cells.push(cell);
    }

    if let Some(p) = program.predicate() {
        let cell = e.cells[p];
        let condition = e.condition(cell);
        e.b.ins().brif(condition, work, &[], next, &[]);
    } else {
        e.b.ins().jump(work, &[]);
    }
    e.b.switch_to_block(work);
    match program.sink() {
        Sink::Project(values) => {
            let index = e.b.use_var(produced);
            let displacement = e.b.ins().ishl_imm_s(index, 3);
            for (i, &value) in values.iter().enumerate() {
                let cell = e.cells[value];
                let base = load(
                    &mut e.b,
                    I,
                    output,
                    i * size_of::<RawOutput>() + offset_of!(RawOutput, values),
                );
                let address = e.b.ins().iadd(base, displacement);
                store(&mut e.b, cell.value, address, 0);
                if let Some(valid) = cell.valid {
                    let base = load(
                        &mut e.b,
                        I,
                        output,
                        i * size_of::<RawOutput>() + offset_of!(RawOutput, validity),
                    );
                    e.write_bit(base, index, valid);
                }
            }
            let count = e.b.ins().iadd_imm_s(index, 1);
            e.b.def_var(produced, count);
        }
        Sink::Aggregate { keys, aggregates } if keys.is_empty() => {
            for (a, &(count, current)) in aggregates.iter().zip(&globals) {
                let existing = e.b.use_var(current);
                let seen = e.b.use_var(count);
                let (seen, existing) = e.update(a, seen, existing);
                e.b.def_var(count, seen);
                e.b.def_var(current, existing);
            }
        }
        Sink::Aggregate { keys, aggregates } => {
            let layout = GroupLayout {
                state,
                mask,
                shift,
                max_inserts,
                stride: (4 + aggregates.len() * 2).next_power_of_two() * 8,
            };
            let slot = e.group_slot(keys, layout, produced);
            for (i, a) in aggregates.iter().enumerate() {
                let offset = 32 + i * 16;
                let count = load(&mut e.b, I, slot, offset);
                let ty = value_type(program.nodes()[a.value].ty);
                let current = load(&mut e.b, ty, slot, offset + 8);
                let (count, current) = e.update(a, count, current);
                store(&mut e.b, count, slot, offset);
                if a.kind != AggregateKind::Count {
                    store(&mut e.b, current, slot, offset + 8);
                }
            }
        }
    }
    e.b.ins().jump(next, &[]);
    e.b.switch_to_block(next);
    let index = e.b.ins().iadd_imm_s(row, 1);
    e.b.ins().jump(head, &[BlockArg::Value(index)]);
    e.b.switch_to_block(exit);
    for (i, &(count, value)) in globals.iter().enumerate() {
        let count = e.b.use_var(count);
        let value = e.b.use_var(value);
        store(&mut e.b, count, state, i * 16);
        store(&mut e.b, value, state, i * 16 + 8);
    }
    let result = e.b.use_var(produced);
    e.b.ins().return_(&[result]);
    e.b.seal_all_blocks();
    e.b.finalize(config);
}

struct GroupLayout {
    state: Value,
    mask: Value,
    shift: Value,
    max_inserts: Value,
    stride: usize,
}

fn value_type(ty: Type) -> cranelift_codegen::ir::Type {
    if ty == Type::F64 { F } else { I }
}

fn load(
    b: &mut FunctionBuilder<'_>,
    ty: cranelift_codegen::ir::Type,
    base: Value,
    offset: usize,
) -> Value {
    b.ins().load(ty, MemFlagsData::new(), base, offset as i32)
}

fn store(b: &mut FunctionBuilder<'_>, value: Value, base: Value, offset: usize) {
    b.ins()
        .store(MemFlagsData::new(), value, base, offset as i32);
}

impl Emitter<'_> {
    fn bit(&mut self, base: Value, index: Value) -> Value {
        let byte = self.b.ins().ushr_imm_s(index, 3);
        let shift = self.b.ins().band_imm_s(index, 7);
        let address = self.b.ins().iadd(base, byte);
        let value = self.b.ins().uload8(I, MemFlagsData::new(), address, 0);
        let value = self.b.ins().ushr(value, shift);
        let value = self.b.ins().band_imm_s(value, 1);
        self.b.ins().ireduce(types::I8, value)
    }

    fn write_bit(&mut self, base: Value, index: Value, valid: Value) {
        let byte = self.b.ins().ushr_imm_s(index, 3);
        let shift = self.b.ins().band_imm_s(index, 7);
        let address = self.b.ins().iadd(base, byte);
        let value = self.b.ins().uload8(I, MemFlagsData::new(), address, 0);
        let bit = self.b.ins().uextend(I, valid);
        let bit = self.b.ins().ishl(bit, shift);
        let value = self.b.ins().bor(value, bit);
        self.b.ins().istore8(MemFlagsData::new(), value, address, 0);
    }

    fn valid(&mut self, cell: Cell) -> Value {
        cell.valid
            .unwrap_or_else(|| self.b.ins().iconst(types::I8, 1))
    }

    fn both_valid(&mut self, a: Cell, b: Cell) -> Option<Value> {
        match (a.valid, b.valid) {
            (Some(a), Some(b)) => Some(self.b.ins().band(a, b)),
            (a, b) => a.or(b),
        }
    }

    fn condition(&mut self, a: Cell) -> Value {
        let truth = self.b.ins().icmp_imm_s(IntCC::NotEqual, a.value, 0);
        if let Some(valid) = a.valid {
            self.b.ins().band(truth, valid)
        } else {
            truth
        }
    }

    fn key(&mut self, value: Value) -> Value {
        if self.b.func.dfg.value_type(value) != F {
            return value;
        }
        let bits = self.b.ins().bitcast(I, MemFlagsData::new(), value);
        let sign = self.b.ins().sshr_imm_s(bits, 63);
        let flip = self.b.ins().ushr_imm_s(sign, 1);
        self.b.ins().bxor(bits, flip)
    }

    fn normalize_cmp(&mut self, key: Value) -> Value {
        let neg_zero = self.b.ins().icmp_imm_s(IntCC::Equal, key, -1);
        self.b.ins().select(neg_zero, self.zero, key)
    }

    fn cmp(&mut self, op: IntCC, a: Value, b: Value) -> Value {
        let a = self.key(a);
        let b = self.key(b);
        self.b.ins().icmp(op, a, b)
    }

    fn node(&mut self, node: Node) -> Cell {
        let mut valid = None;
        let value = match node.op {
            Op::Input(i) => {
                let offset = i * size_of::<RawInput>();
                let values = load(
                    &mut self.b,
                    I,
                    self.input,
                    offset + offset_of!(RawInput, values),
                );
                if self.nullable {
                    let ptr = load(
                        &mut self.b,
                        I,
                        self.input,
                        offset + offset_of!(RawInput, validity),
                    );
                    let start = load(
                        &mut self.b,
                        I,
                        self.input,
                        offset + offset_of!(RawInput, null_offset),
                    );
                    let index = self.b.ins().iadd(self.row, start);
                    valid = Some(self.bit(ptr, index));
                }
                if node.ty == Type::Bool {
                    let start = load(
                        &mut self.b,
                        I,
                        self.input,
                        offset + offset_of!(RawInput, value_offset),
                    );
                    let index = self.b.ins().iadd(self.row, start);
                    let value = self.bit(values, index);
                    self.b.ins().uextend(I, value)
                } else {
                    let offset = self.b.ins().ishl_imm_s(self.row, 3);
                    let address = self.b.ins().iadd(values, offset);
                    load(&mut self.b, value_type(node.ty), address, 0)
                }
            }
            Op::Constant(bits) => {
                if bits.is_none() {
                    valid = Some(self.b.ins().iconst(types::I8, 0));
                }
                let bits = bits.unwrap_or(0);
                if node.ty == Type::F64 {
                    self.b
                        .ins()
                        .f64const(cranelift_codegen::ir::immediates::Ieee64::with_bits(bits))
                } else {
                    self.b.ins().iconst(
                        I,
                        if node.ty == Type::Bool {
                            (bits != 0) as i64
                        } else {
                            bits as i64
                        },
                    )
                }
            }
            Op::Binary(op, a, b) => {
                let (a, b) = (self.cells[a], self.cells[b]);
                valid = self.both_valid(a, b);
                match op {
                    Binary::Add | Binary::Sub | Binary::Mul | Binary::Div => {
                        self.arithmetic(op, node.ty, a.value, b.value, &mut valid)
                    }
                    Binary::And | Binary::Or => {
                        if let Some(both) = valid {
                            let va = self.valid(a);
                            let vb = self.valid(b);
                            let cc = if op == Binary::And {
                                IntCC::Equal
                            } else {
                                IntCC::NotEqual
                            };
                            let ta = self.b.ins().icmp_imm_s(cc, a.value, 0);
                            let tb = self.b.ins().icmp_imm_s(cc, b.value, 0);
                            let ta = self.b.ins().band(ta, va);
                            let tb = self.b.ins().band(tb, vb);
                            let any = self.b.ins().bor(ta, tb);
                            valid = Some(self.b.ins().bor(both, any));
                        }
                        if op == Binary::And {
                            self.b.ins().band(a.value, b.value)
                        } else {
                            self.b.ins().bor(a.value, b.value)
                        }
                    }
                    _ => {
                        let cc = match op {
                            Binary::Eq | Binary::BitEq => IntCC::Equal,
                            Binary::Ne => IntCC::NotEqual,
                            Binary::Lt => IntCC::SignedLessThan,
                            Binary::Le => IntCC::SignedLessThanOrEqual,
                            Binary::Gt => IntCC::SignedGreaterThan,
                            Binary::Ge => IntCC::SignedGreaterThanOrEqual,
                            _ => unreachable!(),
                        };
                        let is_float = self.b.func.dfg.value_type(a.value) == F;
                        let (a, b) = (self.key(a.value), self.key(b.value));
                        let (a, b) = if op != Binary::BitEq && is_float {
                            (self.normalize_cmp(a), self.normalize_cmp(b))
                        } else {
                            (a, b)
                        };
                        let c = self.b.ins().icmp(cc, a, b);
                        self.b.ins().uextend(I, c)
                    }
                }
            }
            Op::Not(a) => {
                let a = self.cells[a];
                valid = a.valid;
                self.b.ins().bxor_imm_s(a.value, 1)
            }
            Op::IsNull(a) => {
                if let Some(a) = self.cells[a].valid {
                    let a = self.b.ins().bxor_imm_s(a, 1);
                    self.b.ins().uextend(I, a)
                } else {
                    self.zero
                }
            }
            Op::NullIf(a, b) => {
                let (a, b) = (self.cells[a], self.cells[b]);
                let eq = self.cmp(IntCC::Equal, a.value, b.value);
                let vb = self.valid(b);
                let eq = self.b.ins().band(eq, vb);
                let neq = self.b.ins().bxor_imm_s(eq, 1);
                let va = self.valid(a);
                valid = Some(self.b.ins().band(va, neq));
                a.value
            }
            Op::Fma(a, b, c) => {
                let (a, b, c) = (self.cells[a], self.cells[b], self.cells[c]);
                let ab = Cell {
                    value: a.value,
                    valid: self.both_valid(a, b),
                };
                valid = self.both_valid(ab, c);
                self.b.ins().fma(a.value, b.value, c.value)
            }
            Op::Select(cond, a, b) => {
                let test = self.condition(self.cells[cond]);
                let (a, b) = (self.cells[a], self.cells[b]);
                if a.valid.is_some() || b.valid.is_some() {
                    let va = self.valid(a);
                    let vb = self.valid(b);
                    valid = Some(self.b.ins().select(test, va, vb));
                }
                self.b.ins().select(test, a.value, b.value)
            }
        };
        Cell { value, valid }
    }

    fn arithmetic(
        &mut self,
        op: Binary,
        ty: Type,
        a: Value,
        b: Value,
        valid: &mut Option<Value>,
    ) -> Value {
        match (ty, op) {
            (Type::F64, Binary::Add) => self.b.ins().fadd(a, b),
            (Type::F64, Binary::Sub) => self.b.ins().fsub(a, b),
            (Type::F64, Binary::Mul) => self.b.ins().fmul(a, b),
            (Type::F64, Binary::Div) => self.b.ins().fdiv(a, b),
            (_, Binary::Add) => self.b.ins().iadd(a, b),
            (_, Binary::Sub) => self.b.ins().isub(a, b),
            (_, Binary::Mul) => self.b.ins().imul(a, b),
            (_, Binary::Div) => {
                let nonzero = self.b.ins().icmp_imm_s(IntCC::NotEqual, b, 0);
                let min = self.b.ins().icmp_imm_s(IntCC::Equal, a, i64::MIN);
                let neg = self.b.ins().icmp_imm_s(IntCC::Equal, b, -1);
                let overflow = self.b.ins().band(min, neg);
                let fits = self.b.ins().bxor_imm_s(overflow, 1);
                let safe = self.b.ins().band(nonzero, fits);
                *valid = Some(if let Some(valid) = *valid {
                    self.b.ins().band(valid, safe)
                } else {
                    safe
                });
                let b = self.b.ins().select(safe, b, self.one);
                self.b.ins().sdiv(a, b)
            }
            _ => unreachable!(),
        }
    }

    fn update(&mut self, agg: &Aggregate, count: Value, current: Value) -> (Value, Value) {
        let cell = self.cells[agg.value];
        let valid = self.valid(cell);
        let result = match agg.kind {
            AggregateKind::Count => current,
            AggregateKind::Sum | AggregateKind::Avg => {
                let v = if self.b.func.dfg.value_type(current) == F {
                    self.b.ins().fadd(current, cell.value)
                } else {
                    self.b.ins().iadd(current, cell.value)
                };
                self.b.ins().select(valid, v, current)
            }
            AggregateKind::Min | AggregateKind::Max => {
                let less = self.cmp(
                    if agg.kind == AggregateKind::Min {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::SignedGreaterThan
                    },
                    cell.value,
                    current,
                );
                let empty = self.b.ins().icmp_imm_s(IntCC::Equal, count, 0);
                let change = self.b.ins().bor(less, empty);
                let change = self.b.ins().band(change, valid);
                self.b.ins().select(change, cell.value, current)
            }
        };
        let valid = self.b.ins().uextend(I, valid);
        (self.b.ins().iadd(count, valid), result)
    }

    fn group_slot(&mut self, keys: &[usize], l: GroupLayout, produced: Variable) -> Value {
        let a = self.cells[keys[0]];
        let va = self.valid(a);
        let a = self.b.ins().select(va, a.value, self.zero);
        let mut validity = self.b.ins().uextend(I, va);
        let mut b = self.zero;
        if let Some(&key) = keys.get(1) {
            let cell = self.cells[key];
            let vb = self.valid(cell);
            b = self.b.ins().select(vb, cell.value, self.zero);
            let vb = self.b.ins().uextend(I, vb);
            let shifted = self.b.ins().ishl_imm_s(vb, 1);
            validity = self.b.ins().bor(validity, shifted);
        }
        let hash = self.b.create_block();
        let probe = self.b.create_block();
        let check = self.b.create_block();
        let advance = self.b.create_block();
        let insert = self.b.create_block();
        let init = self.b.create_block();
        let found = self.b.create_block();
        for block in [probe, init, found] {
            self.b.append_block_param(block, I);
        }
        let direct = if keys.len() == 2 {
            let direct = self.b.create_block();
            let va = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, a, 4);
            let vb = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, b, 4);
            let both = self.b.ins().band(va, vb);
            let nonnull = self.b.ins().icmp_imm_s(IntCC::Equal, validity, 3);
            let packed = self.b.ins().band(both, nonnull);
            self.b.ins().brif(packed, direct, &[], hash, &[]);
            self.b.switch_to_block(direct);
            let index = self.b.ins().ishl_imm_s(a, 2);
            let index = self.b.ins().iadd(index, b);
            let offset = self.b.ins().imul_imm_s(index, l.stride as i64);
            let slot = self.b.ins().iadd(l.state, offset);
            let occupied = load(&mut self.b, I, slot, 0);
            self.b.ins().brif(
                occupied,
                found,
                &[BlockArg::Value(slot)],
                init,
                &[BlockArg::Value(slot)],
            );
            DIRECT_SIZE
        } else {
            self.b.ins().jump(hash, &[]);
            0
        };
        self.b.switch_to_block(hash);
        let table = self.b.ins().iadd_imm_s(l.state, (direct * l.stride) as i64);
        let mixed = self.b.ins().imul_imm_s(b, HASH_MULTIPLIER as i64);
        let mixed = self.b.ins().bxor(mixed, a);
        let mixed = self.b.ins().bxor(mixed, validity);
        let mixed = self.b.ins().imul_imm_s(mixed, HASH_MULTIPLIER as i64);
        let index = self.b.ins().ushr(mixed, l.shift);
        self.b.ins().jump(probe, &[BlockArg::Value(index)]);
        self.b.switch_to_block(probe);
        let index = self.b.block_params(probe)[0];
        let offset = self.b.ins().imul_imm_s(index, l.stride as i64);
        let slot = self.b.ins().iadd(table, offset);
        let occupied = load(&mut self.b, I, slot, 0);
        self.b.ins().brif(occupied, check, &[], insert, &[]);
        self.b.switch_to_block(check);
        let ka = load(&mut self.b, I, slot, 8);
        let kb = load(&mut self.b, I, slot, 16);
        let kv = load(&mut self.b, I, slot, 24);
        let ea = self.b.ins().icmp(IntCC::Equal, ka, a);
        let eb = self.b.ins().icmp(IntCC::Equal, kb, b);
        let ev = self.b.ins().icmp(IntCC::Equal, kv, validity);
        let eq = self.b.ins().band(ea, eb);
        let eq = self.b.ins().band(eq, ev);
        self.b
            .ins()
            .brif(eq, found, &[BlockArg::Value(slot)], advance, &[]);
        self.b.switch_to_block(advance);
        let index = self.b.ins().iadd_imm_s(index, 1);
        let index = self.b.ins().band(index, l.mask);
        self.b.ins().jump(probe, &[BlockArg::Value(index)]);
        self.b.switch_to_block(insert);
        let count = self.b.use_var(produced);
        let room = self
            .b
            .ins()
            .icmp(IntCC::UnsignedLessThan, count, l.max_inserts);
        let commit = self.b.create_block();
        let resize = self.b.create_block();
        self.b.ins().brif(room, commit, &[], resize, &[]);
        self.b.switch_to_block(resize);
        let resume = self.b.ins().bor_imm_s(self.row, RESIZE_FLAG as i64);
        self.b.ins().return_(&[resume]);
        self.b.switch_to_block(commit);
        let count = self.b.ins().iadd_imm_s(count, 1);
        self.b.def_var(produced, count);
        self.b.ins().jump(init, &[BlockArg::Value(slot)]);
        self.b.switch_to_block(init);
        let slot = self.b.block_params(init)[0];
        store(&mut self.b, self.one, slot, 0);
        store(&mut self.b, a, slot, 8);
        store(&mut self.b, b, slot, 16);
        store(&mut self.b, validity, slot, 24);
        self.b.ins().jump(found, &[BlockArg::Value(slot)]);
        self.b.switch_to_block(found);
        self.b.block_params(found)[0]
    }
}
