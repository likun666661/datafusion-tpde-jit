//! Lower the row loop directly to machine words while assigning registers.
use crate::Error;
use crate::analysis::Analysis;
use crate::enc::*;
use crate::ir::{Aggregate, AggregateKind, Binary, Node, Op, Program, Sink, Type, Value};
use crate::mem::Executable;
use crate::regalloc::Allocator;
use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CodegenMode {
    Branchy,
    #[default]
    Branchless,
    NeonSimd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileStats {
    pub ir_ops: usize,
    pub code_bytes: usize,
    pub spill_slots: usize,
    pub requested_mode: CodegenMode,
    pub effective_mode: CodegenMode,
}

#[derive(Clone, Copy)]
pub enum InputValues<'a> {
    I64(&'a [i64]),
    F64(&'a [f64]),
    Bool { bytes: &'a [u8], offset: usize },
}

#[derive(Clone, Copy)]
pub struct Input<'a> {
    pub values: InputValues<'a>,
    pub validity: Option<(&'a [u8], usize)>,
}

#[derive(Debug)]
pub struct KernelOutput {
    pub len: usize,
    pub values: Vec<Vec<u64>>,
    pub validity: Vec<Option<Vec<u8>>>,
}

#[repr(C)]
pub struct RawInput {
    pub values: *const u8,
    pub validity: *const u8,
    pub value_offset: usize,
    pub null_offset: usize,
}

#[repr(C)]
pub struct RawOutput {
    pub values: *mut u64,
    pub validity: *mut u8,
}

#[repr(C)]
pub struct Args {
    pub inputs: *const RawInput,
    pub outputs: *const RawOutput,
    pub len: usize,
    pub state: *mut u64,
    pub mask: usize,
    pub shift: usize,
    pub compact: usize,
}

pub const HASH_MULTIPLIER: u64 = 0x9e3779b97f4a7c15;
pub const DIRECT_SIZE: usize = 16;
const ROW: Reg = 8;
const LEN: Reg = 7;
const CURSOR: Reg = 3;
const SELECTED: Reg = 3;
const SLOT: Reg = 2;

pub struct CompiledKernel {
    _code: Option<Executable>,
    entry: unsafe extern "C" fn(*const Args) -> usize,
    stats: CompileStats,
    inputs: Vec<Option<Type>>,
    input_nulls: bool,
    outputs: Vec<bool>,
    layout: Option<TableLayout>,
    compact_inputs: Option<[usize; 2]>,
}

pub type CompiledExprKernel = CompiledKernel;
pub type CompiledFilterProjectKernel = CompiledKernel;
pub type CompiledFusedFilterAggKernel = CompiledKernel;

impl fmt::Debug for CompiledKernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledKernel")
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl CompiledKernel {
    pub fn compile(program: &Program, mode: CodegenMode, input_nulls: bool) -> Result<Self, Error> {
        if program
            .nodes()
            .iter()
            .any(|node| matches!(node.op, Op::Input(i) if i > 1_048_576))
        {
            return Err(Error("input index exceeds the kernel limit".into()));
        }
        let effective_mode = if mode == CodegenMode::NeonSimd
            && program.nodes().iter().any(|n| {
                n.ty == Type::I64 && matches!(n.op, Op::Binary(Binary::Mul | Binary::Div, _, _))
            }) {
            CodegenMode::Branchless
        } else {
            mode
        };
        let analysis = Analysis::new(program, input_nulls, effective_mode == CodegenMode::Branchy);
        let layout = Self::layout(program)?;
        let compact_inputs = (effective_mode != CodegenMode::Branchy)
            .then(|| compact_inputs(program))
            .flatten();
        let (words, spill_slots) = emit(
            program,
            &analysis,
            effective_mode,
            layout.as_ref(),
            compact_inputs.is_some(),
        )?;
        let stats = CompileStats {
            ir_ops: program.expression_ops(),
            code_bytes: words.len() * 4,
            spill_slots,
            requested_mode: mode,
            effective_mode,
        };
        let code = Executable::new(&words)?;
        let entry = unsafe {
            std::mem::transmute::<*const (), unsafe extern "C" fn(*const Args) -> usize>(
                code.entry(),
            )
        };
        let mut kernel = Self::with_entry(program, input_nulls, entry, Some(code), stats)?;
        kernel.compact_inputs = compact_inputs;
        Ok(kernel)
    }

    /// Bind an independently generated kernel to the same checked buffer interface.
    ///
    /// # Safety
    /// The caller retains the executable mapping through every use of the returned
    /// kernel. The function must follow the row-kernel ABI and uphold its bounds,
    /// aliasing and concurrency guarantees for any valid call on this program.
    pub unsafe fn from_external_entry(
        program: &Program,
        input_nulls: bool,
        entry: unsafe extern "C" fn(*const Args) -> usize,
        code_bytes: usize,
    ) -> Result<Self, Error> {
        let stats = CompileStats {
            ir_ops: program.expression_ops(),
            code_bytes,
            spill_slots: 0,
            requested_mode: CodegenMode::Branchless,
            effective_mode: CodegenMode::Branchless,
        };
        Self::with_entry(program, input_nulls, entry, None, stats)
    }

    fn layout(program: &Program) -> Result<Option<TableLayout>, Error> {
        match program.sink() {
            Sink::Project(_) => Ok(None),
            Sink::Aggregate { keys, aggregates } => {
                TableLayout::new(program, keys, aggregates).map(Some)
            }
        }
    }

    fn with_entry(
        program: &Program,
        input_nulls: bool,
        entry: unsafe extern "C" fn(*const Args) -> usize,
        code: Option<Executable>,
        stats: CompileStats,
    ) -> Result<Self, Error> {
        let analysis = Analysis::new(program, input_nulls, false);
        let mut inputs = Vec::new();
        for (i, node) in program.nodes().iter().enumerate() {
            if let Op::Input(index) = node.op
                && analysis.active(i)
            {
                if index > 1_048_576 {
                    return Err(Error("input index exceeds the kernel limit".into()));
                }
                if inputs.len() <= index {
                    inputs.resize(index + 1, None);
                }
                if inputs[index]
                    .replace(node.ty)
                    .is_some_and(|ty| ty != node.ty)
                {
                    return Err(Error("conflicting types for one input".into()));
                }
            }
        }
        let outputs = match program.sink() {
            Sink::Project(v) => v.iter().map(|&v| analysis.nullable[v]).collect(),
            Sink::Aggregate { .. } => Vec::new(),
        };
        let layout = Self::layout(program)?;
        Ok(Self {
            _code: code,
            entry,
            stats,
            inputs,
            input_nulls,
            outputs,
            layout,
            compact_inputs: None,
        })
    }

    pub fn stats(&self) -> CompileStats {
        self.stats
    }

    pub fn project(&self, inputs: &[Input<'_>], len: usize) -> Result<KernelOutput, Error> {
        if self.layout.is_some() {
            return Err(Error(
                "projection requested from an aggregate kernel".into(),
            ));
        }
        let mut values: Vec<_> = self.outputs.iter().map(|_| vec![0; len]).collect();
        let mut validity: Vec<_> = self
            .outputs
            .iter()
            .map(|&valid| valid.then(|| vec![0; len.div_ceil(8)]))
            .collect();
        let output: Vec<_> = values
            .iter_mut()
            .zip(&mut validity)
            .map(|(v, b)| RawOutput {
                values: v.as_mut_ptr(),
                validity: b.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
            })
            .collect();
        let args = Args {
            inputs: std::ptr::null(),
            outputs: output.as_ptr(),
            len,
            state: std::ptr::null_mut(),
            mask: 0,
            shift: 0,
            compact: 0,
        };
        let len = self.call(inputs, args)?;
        for v in &mut values {
            v.truncate(len);
        }
        for bits in validity.iter_mut().flatten() {
            bits.truncate(len.div_ceil(8));
            if let Some(byte) = bits.last_mut()
                && !len.is_multiple_of(8)
            {
                *byte &= (1 << (len % 8)) - 1;
            }
        }
        Ok(KernelOutput {
            len,
            values,
            validity,
        })
    }

    pub fn aggregate_table(&self) -> Result<AggregateTable, Error> {
        let layout = self
            .layout
            .clone()
            .ok_or_else(|| Error("kernel has no aggregate state".into()))?;
        Ok(AggregateTable::new(layout))
    }

    pub fn aggregate(
        &self,
        inputs: &[Input<'_>],
        len: usize,
        table: &mut AggregateTable,
    ) -> Result<(), Error> {
        if self.layout.as_ref() != Some(&table.layout) {
            return Err(Error(
                "aggregate table layout differs from the compiled kernel".into(),
            ));
        }
        let compact = self.compact_inputs.is_some_and(|keys| {
            keys.into_iter().all(|key| {
                if let Some(Input {
                    values: InputValues::I64(values),
                    validity: None,
                }) = inputs.get(key)
                {
                    values
                        .get(..len)
                        .is_some_and(|v| v.iter().all(|&key| (key as u64) < 4))
                } else {
                    false
                }
            })
        });
        if !compact {
            table.reserve(len)?;
        }
        let grouped = table.layout.keys != 0;
        let args = Args {
            inputs: std::ptr::null(),
            outputs: std::ptr::null(),
            len,
            state: table.words.as_mut_ptr(),
            mask: if grouped { table.capacity - 1 } else { 0 },
            shift: if grouped { table.shift() as usize } else { 0 },
            compact: usize::from(compact),
        };
        table.hash_count += self.call(inputs, args)?;
        Ok(())
    }

    fn call(&self, inputs: &[Input<'_>], mut args: Args) -> Result<usize, Error> {
        static ALL_VALID: [u8; 1024] = [255; 1024];
        let len = args.len;
        let dummy = RawInput {
            values: std::ptr::null(),
            validity: std::ptr::null(),
            value_offset: 0,
            null_offset: 0,
        };
        let mut owned_valid = Vec::new();
        if self.input_nulls
            && len > ALL_VALID.len() * 8
            && self.inputs.iter().enumerate().any(|(i, ty)| {
                ty.is_some() && inputs.get(i).is_some_and(|input| input.validity.is_none())
            })
        {
            owned_valid.resize(len.div_ceil(8), 255);
        }
        let all_valid = if owned_valid.is_empty() {
            ALL_VALID.as_ptr()
        } else {
            owned_valid.as_ptr()
        };
        let mut raw = Vec::with_capacity(self.inputs.len());
        for (index, ty) in self.inputs.iter().enumerate() {
            let Some(ty) = ty else {
                raw.push(RawInput { ..dummy });
                continue;
            };
            let input = inputs
                .get(index)
                .ok_or_else(|| Error(format!("missing input {index}")))?;
            let (values, value_offset) = match (ty, input.values) {
                (Type::I64, InputValues::I64(a)) if a.len() >= len => (a.as_ptr().cast(), 0),
                (Type::F64, InputValues::F64(a)) if a.len() >= len => (a.as_ptr().cast(), 0),
                (Type::Bool, InputValues::Bool { bytes, offset })
                    if bitmap_fits(bytes, offset, len) =>
                {
                    (bytes.as_ptr(), offset)
                }
                _ => return Err(Error(format!("invalid values buffer at input {index}"))),
            };
            let (validity, null_offset) = match input.validity {
                None => (all_valid, 0),
                Some((bits, offset)) if self.input_nulls && bitmap_fits(bits, offset, len) => {
                    (bits.as_ptr(), offset)
                }
                _ => return Err(Error(format!("invalid validity buffer at input {index}"))),
            };
            raw.push(RawInput {
                values,
                validity,
                value_offset,
                null_offset,
            });
        }
        args.inputs = raw.as_ptr();
        // The generated code is a leaf with the C ABI. All referenced buffers and the
        // executable mapping stay alive through the call. Bounds were checked above.
        Ok(unsafe { (self.entry)(&args) })
    }
}

fn bitmap_fits(bits: &[u8], offset: usize, len: usize) -> bool {
    offset
        .checked_add(len)
        .is_some_and(|end| end.div_ceil(8) <= bits.len())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TableLayout {
    keys: usize,
    stride: usize,
    values: Vec<(AggregateKind, Type)>,
}

impl TableLayout {
    fn new(program: &Program, keys: &[Value], aggregates: &[Aggregate]) -> Result<Self, Error> {
        if keys.len() > 2 || keys.iter().any(|&v| program.nodes()[v].ty != Type::I64) {
            return Err(Error("aggregate supports at most two i64 keys".into()));
        }
        let values: Vec<_> = aggregates
            .iter()
            .map(|a| (a.kind, program.nodes()[a.value].ty))
            .collect();
        if values.iter().any(|&(kind, ty)| {
            kind != AggregateKind::Count && ty == Type::Bool
                || kind == AggregateKind::Avg && ty != Type::F64
        }) {
            return Err(Error("unsupported aggregate argument type".into()));
        }
        if keys.is_empty() {
            let ints = values.len()
                + values
                    .iter()
                    .filter(|&&(k, t)| k != AggregateKind::Count && t == Type::I64)
                    .count();
            let floats = values
                .iter()
                .filter(|&&(k, t)| k != AggregateKind::Count && t == Type::F64)
                .count();
            if ints > 9 || floats > 8 {
                return Err(Error("global aggregate register budget exceeded".into()));
            }
        }
        let width = if keys.is_empty() { 0 } else { 4 };
        let words = width + values.len() * 2;
        Ok(Self {
            keys: keys.len(),
            stride: words.max(1).next_power_of_two(),
            values,
        })
    }

    fn vector_global(&self) -> bool {
        self.keys == 0
            && self.values.iter().all(|&(kind, ty)| {
                kind == AggregateKind::Count
                    || (matches!(kind, AggregateKind::Sum | AggregateKind::Avg) && ty == Type::F64)
            })
    }

    fn direct(&self) -> usize {
        if self.keys == 2 { DIRECT_SIZE } else { 0 }
    }

    fn state_offset(&self, i: usize) -> usize {
        (if self.keys == 0 { 0 } else { 32 }) + i * 16
    }
}

/// A partition-local accumulator. Grouped state grows at the batch boundary to bound native probes.
pub struct AggregateTable {
    layout: TableLayout,
    words: Vec<u64>,
    capacity: usize,
    hash_count: usize,
}

impl AggregateTable {
    fn new(layout: TableLayout) -> Self {
        let capacity = if layout.keys == 0 { 1 } else { 16 };
        let words = vec![0; (capacity + layout.direct()) * layout.stride];
        Self {
            layout,
            words,
            capacity,
            hash_count: 0,
        }
    }

    pub fn rows(&self) -> impl Iterator<Item = &[u64]> {
        self.words
            .chunks_exact(self.layout.stride)
            .filter(|slot| self.layout.keys == 0 || slot[0] != 0)
    }

    fn shift(&self) -> u32 {
        64 - self.capacity.trailing_zeros()
    }

    fn reserve(&mut self, len: usize) -> Result<(), Error> {
        if self.layout.keys == 0 {
            return Ok(());
        }
        let needed = self
            .hash_count
            .checked_add(len)
            .and_then(|n| n.checked_mul(20))
            .ok_or_else(|| Error("group table size overflow".into()))?
            .div_ceil(13);
        if needed <= self.capacity {
            return Ok(());
        }
        let capacity = needed
            .checked_next_power_of_two()
            .ok_or_else(|| Error("group table capacity overflow".into()))?;
        let stride = self.layout.stride;
        let direct = self.layout.direct();
        let size = capacity
            .checked_add(direct)
            .and_then(|n| n.checked_mul(stride))
            .ok_or_else(|| Error("group table size overflow".into()))?;
        let mut new = Vec::new();
        new.try_reserve_exact(size)
            .map_err(|e| Error(format!("group table: {e}")))?;
        new.resize(size, 0);
        new[..direct * stride].copy_from_slice(&self.words[..direct * stride]);
        for slot in self.words[direct * stride..]
            .chunks_exact(stride)
            .filter(|s| s[0] != 0)
        {
            let mut index =
                (hash(slot[1], slot[2], slot[3]) >> (64 - capacity.trailing_zeros())) as usize;
            loop {
                let offset = (index + direct) * stride;
                if new[offset] == 0 {
                    new[offset..offset + stride].copy_from_slice(slot);
                    break;
                }
                index = (index + 1) & (capacity - 1);
            }
        }
        self.words = new;
        self.capacity = capacity;
        Ok(())
    }
}

fn hash(a: u64, b: u64, valid: u64) -> u64 {
    (a ^ b.wrapping_mul(HASH_MULTIPLIER) ^ valid).wrapping_mul(HASH_MULTIPLIER)
}

struct Emitter<'a> {
    asm: Asm,
    regs: Allocator<'a>,
    program: &'a Program,
    analysis: &'a Analysis,
    mode: CodegenMode,
    simd: bool,
}

fn compact_inputs(program: &Program) -> Option<[usize; 2]> {
    let Sink::Aggregate { keys, .. } = program.sink() else {
        return None;
    };
    let &[a, b] = keys.as_slice() else {
        return None;
    };
    match (program.nodes()[a].op, program.nodes()[b].op) {
        (Op::Input(a), Op::Input(b)) => Some([a, b]),
        _ => None,
    }
}

fn emit(
    program: &Program,
    analysis: &Analysis,
    mode: CodegenMode,
    layout: Option<&TableLayout>,
    compact: bool,
) -> Result<(Vec<u32>, usize), Error> {
    let globals = layout
        .filter(|l| l.keys == 0)
        .map(global_registers)
        .unwrap_or_default();
    let mut reserved_x = 0;
    let mut reserved_v = 0;
    for &(count, value) in &globals {
        reserved_x |= 1 << count;
        if let Some((bank, reg)) = value {
            if bank == Bank::X {
                reserved_x |= 1 << reg
            } else {
                reserved_v |= 1 << reg
            }
        }
    }
    if layout.is_some_and(|l| l.keys != 0) {
        reserved_x |= ((1 << 8) - 1) << 19;
    }
    let simd = mode == CodegenMode::NeonSimd;
    let mut emitter = Emitter {
        asm: Asm::default(),
        regs: Allocator::new(program, analysis, simd, reserved_x, reserved_v),
        program,
        analysis,
        mode,
        simd,
    };
    emitter.asm.load(Bank::X, 1, 0, 0);
    emitter.asm.load(Bank::X, LEN, 0, 16);
    emitter.asm.mov(ROW, ZERO);
    emitter.asm.mov(CURSOR, ZERO);
    match layout {
        None => emitter.asm.load(Bank::X, 2, 0, 8),
        Some(l) if l.keys == 0 => emitter.global_state(l, &globals, true),
        Some(_) => {
            emitter.asm.mov(24, ZERO);
            emitter.asm.load(Bank::X, 25, 0, 32);
            emitter.asm.load(Bank::X, 26, 0, 40);
        }
    }
    let mut used = RegisterUsage::default();
    let direct_end = if compact {
        let general = emitter.asm.label();
        let done = emitter.asm.label();
        emitter
            .asm
            .load(Bank::X, 4, 0, std::mem::offset_of!(Args, compact));
        emitter.asm.cbz(4, general);
        emitter.loops(layout, &globals, (reserved_x, reserved_v), true, &mut used);
        emitter.asm.b(done);
        emitter.asm.bind(general);
        Some(done)
    } else {
        None
    };
    emitter.loops(layout, &globals, (reserved_x, reserved_v), false, &mut used);
    if let Some(done) = direct_end {
        emitter.asm.bind(done);
    }
    let RegisterUsage {
        x: touched_x,
        v: touched_v,
        spills,
    } = used;
    match layout {
        None => emitter.asm.mov(0, CURSOR),
        Some(l) if l.keys == 0 => {
            emitter.global_state(l, &globals, false);
            emitter.asm.mov(0, ZERO);
        }
        Some(_) => emitter.asm.mov(0, 24),
    }

    let mut saved = Vec::new();
    for reg in 19..=28 {
        if touched_x & (1 << reg) != 0 {
            saved.push((Bank::X, reg));
        }
    }
    for reg in 8..=15 {
        if touched_v & (1 << reg) != 0 {
            saved.push((Bank::D, reg));
        }
    }
    let save_offset = spills * 16;
    let frame = (save_offset + saved.len() * 8).next_multiple_of(16);
    let mut asm = Asm::default();
    asm.word(0xa9bf7bfd); // stp x29, x30, [sp, #-16]!
    asm.add_imm(29, SP, 0);
    adjust_stack(&mut asm, frame, false);
    for (i, &(bank, reg)) in saved.iter().enumerate() {
        asm.store(bank, reg, SP, save_offset + i * 8);
    }
    asm.words.extend(emitter.asm.finish()?);
    for (i, &(bank, reg)) in saved.iter().enumerate().rev() {
        asm.load(bank, reg, SP, save_offset + i * 8);
    }
    adjust_stack(&mut asm, frame, true);
    asm.word(0xa8c17bfd); // ldp x29, x30, [sp], #16
    asm.word(0xd65f03c0); // ret
    Ok((asm.finish()?, spills))
}

fn adjust_stack(asm: &mut Asm, frame: usize, add: bool) {
    if frame == 0 {
        return;
    }
    if frame < 4096 {
        if add {
            asm.add_imm(SP, SP, frame as u32)
        } else {
            asm.sub_imm(SP, SP, frame as u32)
        }
    } else if add {
        asm.imm(16, frame as u64);
        asm.r3(0x8b206000, SP, SP, 16);
    } else {
        for _ in 0..frame / 4096 {
            asm.r2(0xd1400400, SP, SP); // sub sp, sp, #1, lsl #12
            asm.store(Bank::X, ZERO, SP, 0);
        }
        asm.sub_imm(SP, SP, (frame % 4096) as u32);
    }
}

type GlobalRegisters = (Reg, Option<(Bank, Reg)>);

fn global_registers(layout: &TableLayout) -> Vec<GlobalRegisters> {
    let mut integer = 19..=28;
    let mut float = 8..=15;
    layout
        .values
        .iter()
        .map(|&(kind, ty)| {
            let count = integer.next().unwrap();
            let value = if kind == AggregateKind::Count {
                None
            } else if ty == Type::F64 {
                Some((Bank::D, float.next().unwrap()))
            } else {
                Some((Bank::X, integer.next().unwrap()))
            };
            (count, value)
        })
        .collect()
}

#[derive(Default)]
struct RegisterUsage {
    x: u32,
    v: u32,
    spills: usize,
}

impl RegisterUsage {
    fn record(&mut self, allocator: &Allocator<'_>) {
        self.x |= allocator.touched_x;
        self.v |= allocator.touched_v;
        self.spills = self.spills.max(allocator.spills);
    }
}

impl Emitter<'_> {
    fn loops(
        &mut self,
        layout: Option<&TableLayout>,
        globals: &[GlobalRegisters],
        (reserved_x, reserved_v): (u32, u32),
        direct: bool,
        used: &mut RegisterUsage,
    ) {
        if self.mode == CodegenMode::NeonSimd {
            self.simd = true;
            self.regs = Allocator::new(self.program, self.analysis, true, reserved_x, reserved_v);
            self.row_loop(layout, globals, direct);
            if layout.is_some_and(TableLayout::vector_global) {
                for &(_, value) in globals {
                    if let Some((Bank::D, r)) = value {
                        self.asm.r2(0x7e70d800, r, r); // faddp d, v.2d
                    }
                }
            }
            used.record(&self.regs);
        }
        self.simd = false;
        self.regs = Allocator::new(self.program, self.analysis, false, reserved_x, reserved_v);
        self.row_loop(layout, globals, direct);
        used.record(&self.regs);
    }

    fn row_loop(
        &mut self,
        layout: Option<&TableLayout>,
        globals: &[GlobalRegisters],
        direct: bool,
    ) {
        let head = self.asm.label();
        let next = self.asm.label();
        let exit = self.asm.label();
        let step = if self.simd { 2 } else { 1 };
        self.asm.bind(head);
        if self.simd {
            self.asm.add_imm(4, ROW, 1);
            self.asm.cmp(4, LEN);
        } else {
            self.asm.cmp(ROW, LEN);
        }
        self.asm.b_cond(Cond::Hs, exit);
        for (i, node) in self.program.nodes().iter().copied().enumerate() {
            if !self.analysis.active(i) {
                continue;
            }
            self.regs.unpin();
            self.node(i, node);
            for operand in node.op.operands().into_iter().flatten() {
                self.regs.consume(operand, i);
            }
            if self.analysis.predicate_at == Some(i) {
                self.regs.unpin();
                self.predicate_mask(i, 4, 0);
                // Invert the short conditional around the long jump so large kernels
                // can still skip the remainder of the row body.
                let rejected = self.asm.label();
                let passed = self.asm.label();
                self.asm.cbz(4, rejected);
                self.asm.b(passed);
                self.asm.bind(rejected);
                self.asm.b(next);
                self.asm.bind(passed);
                self.regs.consume(i, i);
            }
        }
        match self.program.sink() {
            Sink::Project(values) => self.project(values),
            Sink::Aggregate { keys, aggregates } => {
                self.aggregate(layout.unwrap(), keys, aggregates, globals, direct);
            }
        }
        self.asm.bind(next);
        self.asm.add_imm(ROW, ROW, step);
        self.asm.b(head);
        self.asm.bind(exit);
    }

    fn node(&mut self, value: Value, node: Node) {
        let mut args = [(ZERO, None); 3];
        for (i, operand) in node.op.operands().into_iter().flatten().enumerate() {
            args[i] = (
                self.regs.value(&mut self.asm, operand),
                self.regs.validity(&mut self.asm, operand),
            );
        }
        let bank = self.regs.bank(value);
        let d = self.regs.value(&mut self.asm, value);
        let valid = self.regs.validity(&mut self.asm, value);
        let mask_bank = self.regs.mask_bank();
        let [(a, va), (b, vb), (c, vc)] = args;
        match node.op {
            Op::Input(index) => self.input(index, bank, node.ty, d, valid),
            Op::Constant(value) => {
                self.constant(bank, d, value.unwrap_or(0));
                if let Some(valid) = valid {
                    self.constant(mask_bank, valid, 0);
                }
            }
            Op::Binary(op @ (Binary::And | Binary::Or), _, _) => {
                let (test, logic) = if op == Binary::And {
                    (BIC, AND)
                } else {
                    (AND, OR)
                };
                self.mask_op(logic, d, a, b);
                if let Some(valid) = valid {
                    self.copy_valid(valid, va);
                    self.mask_op(test, self.mask_scratch(), valid, a);
                    self.copy_valid(valid, vb);
                    self.mask_op(test, self.mask_scratch2(), valid, b);
                    self.mask_op(
                        OR,
                        self.mask_scratch(),
                        self.mask_scratch(),
                        self.mask_scratch2(),
                    );
                    self.combine_valid(valid, va, vb);
                    self.mask_op(OR, valid, valid, self.mask_scratch());
                }
            }
            Op::Binary(op @ (Binary::Add | Binary::Sub | Binary::Mul | Binary::Div), _, _) => {
                let instruction = match (bank, node.ty, op) {
                    (Bank::X, _, Binary::Add) => ADD,
                    (Bank::X, _, Binary::Sub) => SUB,
                    (Bank::X, _, Binary::Mul) => MUL,
                    (Bank::X, _, Binary::Div) => SDIV,
                    (Bank::D, _, Binary::Add) => FADD,
                    (Bank::D, _, Binary::Sub) => FSUB,
                    (Bank::D, _, Binary::Mul) => FMUL,
                    (Bank::D, _, Binary::Div) => FDIV,
                    (Bank::Q, Type::I64, Binary::Add) => VADD,
                    (Bank::Q, Type::I64, Binary::Sub) => VSUB,
                    (Bank::Q, Type::F64, Binary::Add) => VFADD,
                    (Bank::Q, Type::F64, Binary::Sub) => VFSUB,
                    (Bank::Q, Type::F64, Binary::Mul) => VFMUL,
                    (Bank::Q, Type::F64, Binary::Div) => VFDIV,
                    _ => unreachable!(),
                };
                self.asm.r3(instruction, d, a, b);
                if let Some(valid) = valid {
                    self.combine_valid(valid, va, vb);
                    if instruction == SDIV {
                        self.asm.cmp_zero(b);
                        self.asm.mask(4, Cond::Ne);
                        self.asm.r3(AND, valid, valid, 4);
                        self.asm.imm(4, i64::MIN as u64);
                        self.asm.cmp(a, 4);
                        self.asm.mask(4, Cond::Eq);
                        self.asm.imm(5, u64::MAX);
                        self.asm.cmp(b, 5);
                        self.asm.mask(5, Cond::Eq);
                        self.asm.r3(AND, 4, 4, 5);
                        self.asm.r3(BIC, valid, valid, 4);
                    }
                }
            }
            Op::Binary(op, lhs, _) => {
                self.compare(op, self.program.nodes()[lhs].ty, d, a, b);
                if let Some(valid) = valid {
                    self.combine_valid(valid, va, vb);
                }
            }
            Op::Not(_) => {
                self.asm.not(mask_bank, d, a);
                if let Some(valid) = valid {
                    self.copy_valid(valid, va);
                }
            }
            Op::IsNull(_) => {
                if let Some(va) = va {
                    self.asm.not(mask_bank, d, va)
                } else {
                    self.constant(mask_bank, d, 0)
                }
            }
            Op::NullIf(_, _) => {
                let valid = valid.unwrap();
                self.compare(Binary::BitEq, node.ty, valid, a, b);
                if let Some(vb) = vb {
                    self.mask_op(AND, valid, valid, vb);
                }
                if let Some(va) = va {
                    self.mask_op(BIC, valid, va, valid);
                } else {
                    self.asm.not(mask_bank, valid, valid);
                }
                self.asm.move_value(bank, d, a);
            }
            Op::Fma(_, _, _) => {
                if self.simd {
                    self.asm.move_value(Bank::Q, d, c);
                    self.asm.r3(0x4e60cc00, d, a, b); // fmla .2d
                } else {
                    self.asm.r3(0x1f400000 | (u32::from(c) << 10), d, a, b);
                }
                if let Some(valid) = valid {
                    self.combine_valid(valid, va, vb);
                    if let Some(vc) = vc {
                        self.mask_op(AND, valid, valid, vc);
                    }
                }
            }
            Op::Select(_, _, _) => {
                let cond = if let Some(va) = va {
                    self.mask_op(AND, self.mask_scratch(), a, va);
                    self.mask_scratch()
                } else {
                    a
                };
                if self.simd {
                    self.asm.move_value(Bank::Q, d, cond);
                    self.asm.r3(VBSL, d, b, c);
                    if let Some(valid) = valid {
                        self.asm.move_value(Bank::Q, valid, cond);
                        self.copy_valid(30, vb);
                        self.copy_valid(31, vc);
                        self.asm.r3(VBSL, valid, 30, 31);
                    }
                } else if self.mode == CodegenMode::Branchy {
                    let otherwise = self.asm.label();
                    let done = self.asm.label();
                    self.asm.cbz(cond, otherwise);
                    self.asm.move_value(bank, d, b);
                    if let Some(valid) = valid {
                        self.copy_valid(valid, vb)
                    }
                    self.asm.b(done);
                    self.asm.bind(otherwise);
                    self.asm.move_value(bank, d, c);
                    if let Some(valid) = valid {
                        self.copy_valid(valid, vc)
                    }
                    self.asm.bind(done);
                } else {
                    self.asm.cmp_zero(cond);
                    self.asm.select(bank, d, b, c, Cond::Ne);
                    if let Some(valid) = valid {
                        self.copy_valid(4, vb);
                        self.copy_valid(5, vc);
                        self.asm.select(Bank::X, valid, 4, 5, Cond::Ne);
                    }
                }
            }
        }
    }

    fn mask_scratch(&self) -> Reg {
        if self.simd { 30 } else { 4 }
    }

    fn mask_scratch2(&self) -> Reg {
        if self.simd { 31 } else { 5 }
    }

    fn mask_op(&mut self, op: u32, d: Reg, a: Reg, b: Reg) {
        let op = if self.simd {
            match op {
                AND => VAND,
                OR => VOR,
                BIC => VBIC,
                _ => unreachable!(),
            }
        } else {
            op
        };
        self.asm.r3(op, d, a, b);
    }

    fn constant(&mut self, bank: Bank, d: Reg, bits: u64) {
        if bank == Bank::X {
            if bits == u64::MAX {
                self.asm.not(Bank::X, d, ZERO)
            } else {
                self.asm.imm(d, bits)
            }
        } else {
            self.asm.imm(16, bits);
            self.asm.copy_from_x(bank, d, 16);
        }
    }

    fn copy_valid(&mut self, d: Reg, valid: Option<Reg>) {
        if let Some(r) = valid {
            self.asm.move_value(self.regs.mask_bank(), d, r);
        } else {
            self.constant(self.regs.mask_bank(), d, u64::MAX);
        }
    }

    fn combine_valid(&mut self, d: Reg, a: Option<Reg>, b: Option<Reg>) {
        match (a, b) {
            (Some(a), Some(b)) => self.mask_op(AND, d, a, b),
            _ => self.copy_valid(d, a.or(b)),
        }
    }

    fn bitmap(&mut self, d: Reg, pointer: Reg, offset: Reg, lane: u32) {
        self.asm.r3(ADD, 5, ROW, offset);
        if lane != 0 {
            self.asm.add_imm(5, 5, lane);
        }
        self.asm.lsr(6, 5, 3);
        self.asm.low_bits(5, 5, 3);
        self.asm.byte(true, 6, pointer, 6);
        self.asm.r3(LSRV, 6, 6, 5);
        self.asm.low_bits(6, 6, 1);
        self.asm.r3(SUB, d, ZERO, 6);
    }

    fn input(&mut self, index: usize, bank: Bank, ty: Type, d: Reg, valid: Option<Reg>) {
        let offset = index * std::mem::size_of::<RawInput>();
        self.asm.addr(4, 1, offset);
        self.asm.load(Bank::X, 17, 4, 0);
        if ty == Type::Bool {
            self.asm.load(Bank::X, 16, 4, 16);
            if self.simd {
                for lane in 0..2 {
                    self.bitmap(6, 17, 16, lane);
                    self.asm.insert_lane(d, 6, lane);
                }
            } else {
                self.bitmap(d, 17, 16, 0);
            }
        } else if self.simd {
            self.asm.r3(ADD | (3 << 10), 17, 17, ROW);
            self.asm.load(Bank::Q, d, 17, 0);
        } else {
            self.asm.indexed(true, bank, d, 17, ROW);
        }
        if let Some(valid) = valid {
            self.asm.load(Bank::X, 17, 4, 8);
            self.asm.load(Bank::X, 16, 4, 24);
            if self.simd {
                for lane in 0..2 {
                    self.bitmap(6, 17, 16, lane);
                    self.asm.insert_lane(valid, 6, lane);
                }
            } else {
                self.bitmap(valid, 17, 16, 0);
            }
        }
    }

    fn compare(&mut self, op: Binary, ty: Type, d: Reg, mut a: Reg, mut b: Reg) {
        let equality = matches!(op, Binary::Eq | Binary::BitEq | Binary::Ne);
        if self.simd {
            if ty == Type::Bool && !equality {
                (a, b) = (b, a);
            }
            let instruction = match op {
                Binary::Eq | Binary::BitEq | Binary::Ne => VCEQ,
                Binary::Lt | Binary::Gt => VCGT,
                Binary::Le | Binary::Ge => VCGE,
                _ => unreachable!(),
            };
            if matches!(op, Binary::Lt | Binary::Le) {
                (a, b) = (b, a);
            }
            if ty == Type::F64 && !equality {
                self.vector_float_order(a, b, d, instruction == VCGT);
            } else {
                self.asm.r3(instruction, d, a, b);
                if ty == Type::F64 && op != Binary::BitEq {
                    self.asm.r3(VFCEQ, 30, a, b);
                    self.asm.r3(VOR, d, d, 30);
                }
            }
            if op == Binary::Ne {
                self.asm.not(Bank::Q, d, d);
            }
        } else {
            if ty == Type::F64 {
                self.asm.copy_to_x(Bank::D, 4, a, 0);
                self.asm.copy_to_x(Bank::D, 5, b, 0);
                if op != Binary::BitEq {
                    self.asm.imm(6, i64::MIN as u64);
                    for r in [4, 5] {
                        self.asm.cmp(r, 6);
                        self.asm.select(Bank::X, r, ZERO, r, Cond::Eq);
                    }
                }
                if !equality {
                    order_key(&mut self.asm, 4, 6);
                    order_key(&mut self.asm, 5, 6);
                }
                (a, b) = (4, 5);
            }
            if ty == Type::Bool && !equality {
                (a, b) = (b, a);
            }
            let cond = match op {
                Binary::Eq | Binary::BitEq => Cond::Eq,
                Binary::Ne => Cond::Ne,
                Binary::Lt => Cond::Lt,
                Binary::Le => Cond::Le,
                Binary::Gt => Cond::Gt,
                Binary::Ge => Cond::Ge,
                _ => unreachable!(),
            };
            self.asm.cmp(a, b);
            self.asm.mask(d, cond);
        }
    }

    fn vector_float_order(&mut self, a: Reg, b: Reg, dest: Reg, strict: bool) {
        // For ordered lanes, IEEE comparison already collapses signed zero. Both FP
        // comparisons are false for NaNs, so use Arrow's total order for those lanes.
        for (key, value) in [(30, a), (31, b)] {
            self.asm.r2(0x4f410400, key, value); // sshr .2d, #63
            self.asm.r2(0x6f7f0400, key, key); // ushr .2d, #1
            self.asm.r3(VXOR, key, key, value);
        }
        let (total, ordered, complement) = if strict {
            (VCGT, VFCGT, VFCGE)
        } else {
            (VCGE, VFCGE, VFCGT)
        };
        self.asm.r3(total, 30, 30, 31);
        self.asm.r3(ordered, dest, a, b);
        self.asm.r3(complement, 31, b, a);
        self.asm.r3(VOR, 31, 31, dest);
        self.asm.r3(VBIC, 30, 30, 31);
        self.asm.r3(VOR, dest, dest, 30);
    }

    fn predicate_mask(&mut self, predicate: Value, d: Reg, lane: u32) {
        let p = self.regs.value(&mut self.asm, predicate);
        let valid = self.regs.validity(&mut self.asm, predicate);
        if self.simd {
            self.asm.copy_to_x(Bank::Q, d, p, lane);
            if let Some(valid) = valid {
                self.asm.copy_to_x(Bank::Q, 16, valid, lane);
                self.asm.r3(AND, d, d, 16);
            }
        } else if let Some(valid) = valid {
            self.asm.r3(AND, d, p, valid);
        } else {
            self.asm.mov(d, p);
        }
    }

    fn project(&mut self, values: &[Value]) {
        let predicate = self
            .program
            .predicate()
            .filter(|_| self.mode != CodegenMode::Branchy);
        if self.simd && predicate.is_none() {
            for (i, &v) in values.iter().enumerate() {
                self.regs.unpin();
                let reg = self.regs.value(&mut self.asm, v);
                let valid = self.regs.validity(&mut self.asm, v);
                self.asm.load(Bank::X, 4, 2, i * 16);
                self.asm.r3(ADD | (3 << 10), 4, 4, CURSOR);
                self.asm.store(Bank::Q, reg, 4, 0);
                if let Some(valid) = valid {
                    for lane in 0..2 {
                        self.asm.copy_to_x(Bank::Q, 6, valid, lane);
                        self.asm.add_imm(17, CURSOR, lane);
                        self.store_bitmap(i, 17);
                    }
                }
            }
            self.asm.add_imm(CURSOR, CURSOR, 2);
            return;
        }
        for lane in 0..if self.simd { 2 } else { 1 } {
            for (i, &v) in values.iter().enumerate() {
                self.regs.unpin();
                let reg = self.regs.value(&mut self.asm, v);
                let valid = self.regs.validity(&mut self.asm, v);
                let bank = self.regs.bank(v);
                self.asm.load(Bank::X, 4, 2, i * 16);
                if self.simd {
                    self.asm.copy_to_x(bank, 6, reg, lane);
                    self.asm.indexed(false, Bank::X, 6, 4, CURSOR);
                } else {
                    self.asm.indexed(false, bank, reg, 4, CURSOR);
                }
                if let Some(valid) = valid {
                    self.asm.copy_to_x(self.regs.mask_bank(), 6, valid, lane);
                    self.store_bitmap(i, CURSOR);
                }
            }
            if let Some(p) = predicate {
                self.regs.unpin();
                self.predicate_mask(p, 5, lane);
                self.asm.r3(SUB, CURSOR, CURSOR, 5);
            } else {
                self.asm.add_imm(CURSOR, CURSOR, 1);
            }
        }
    }

    fn store_bitmap(&mut self, i: usize, index: Reg) {
        self.asm.load(Bank::X, 4, 2, i * 16 + 8);
        self.asm.low_bits(5, index, 3);
        self.asm.lsr(17, index, 3);
        self.asm.imm(16, 1);
        self.asm.r3(LSLV, 5, 16, 5);
        self.asm.r3(AND, 6, 6, 5);
        self.asm.byte(true, 16, 4, 17);
        self.asm.r3(BIC, 16, 16, 5);
        self.asm.r3(OR, 16, 16, 6);
        self.asm.byte(false, 16, 4, 17);
    }

    fn global_state(&mut self, layout: &TableLayout, regs: &[GlobalRegisters], load: bool) {
        self.asm.load(Bank::X, SLOT, 0, 24);
        for (i, &(count, value)) in regs.iter().enumerate() {
            let offset = layout.state_offset(i);
            let mut transfer = |bank, reg, offset| {
                if load {
                    self.asm.load(bank, reg, SLOT, offset)
                } else {
                    self.asm.store(bank, reg, SLOT, offset)
                }
            };
            transfer(Bank::X, count, offset);
            if let Some((bank, reg)) = value {
                transfer(bank, reg, offset + 8);
            }
        }
    }

    fn aggregate(
        &mut self,
        layout: &TableLayout,
        keys: &[Value],
        aggregates: &[Aggregate],
        globals: &[GlobalRegisters],
        direct: bool,
    ) {
        let predicate = self
            .program
            .predicate()
            .filter(|_| self.mode != CodegenMode::Branchy);
        if self.simd && layout.vector_global() {
            self.vector_global(predicate, aggregates, globals);
            return;
        }
        for lane in 0..if self.simd { 2 } else { 1 } {
            self.regs.unpin();
            if let Some(p) = predicate {
                self.predicate_mask(p, SELECTED, lane);
            } else {
                self.asm.not(Bank::X, SELECTED, ZERO);
            }
            let done = self.asm.label();
            if direct {
                self.direct_slot(layout, keys, lane);
            } else if !keys.is_empty() {
                // A rejected row must not create a group or probe the table.
                self.asm.cbz(SELECTED, done);
                self.group_slot(layout, keys, lane);
            }
            for (i, agg) in aggregates.iter().enumerate() {
                self.regs.unpin();
                let v = self.regs.value(&mut self.asm, agg.value);
                let valid = self.regs.validity(&mut self.asm, agg.value);
                let vbank = self.regs.bank(agg.value);
                if let Some(valid) = valid {
                    self.asm.copy_to_x(self.regs.mask_bank(), 4, valid, lane);
                    self.asm.r3(AND, 4, 4, SELECTED);
                } else {
                    self.asm.mov(4, SELECTED);
                }
                let offset = layout.state_offset(i);
                let bank = if layout.values[i].1 == Type::F64 {
                    Bank::D
                } else {
                    Bank::X
                };
                let grouped = !keys.is_empty();
                let (count, current) = if grouped {
                    self.asm.load(Bank::X, 5, SLOT, offset);
                    if agg.kind != AggregateKind::Count {
                        self.asm
                            .load(bank, if bank == Bank::D { 30 } else { 6 }, SLOT, offset + 8);
                    }
                    (5, if bank == Bank::D { 30 } else { 6 })
                } else {
                    let (count, value) = globals[i];
                    (count, value.map_or(ZERO, |(_, r)| r))
                };
                if agg.kind != AggregateKind::Count {
                    let argument = if self.simd {
                        self.asm.copy_to_x(vbank, 16, v, lane);
                        if bank == Bank::D {
                            self.asm.copy_from_x(bank, 31, 16);
                            31
                        } else {
                            16
                        }
                    } else {
                        v
                    };
                    self.update(agg.kind, bank, count, current, argument);
                }
                self.asm.r3(SUB, count, count, 4);
                if grouped {
                    self.asm.store(Bank::X, count, SLOT, offset);
                    if agg.kind != AggregateKind::Count {
                        self.asm.store(bank, current, SLOT, offset + 8);
                    }
                }
            }
            self.asm.bind(done);
        }
    }

    fn vector_global(
        &mut self,
        predicate: Option<Value>,
        aggregates: &[Aggregate],
        globals: &[GlobalRegisters],
    ) {
        for (agg, &(count, current)) in aggregates.iter().zip(globals) {
            self.regs.unpin();
            let sel = predicate.map(|p| {
                let data = self.regs.value(&mut self.asm, p);
                let valid = self.regs.validity(&mut self.asm, p);
                (data, valid)
            });
            let arg = self.regs.value(&mut self.asm, agg.value);
            let valid = self.regs.validity(&mut self.asm, agg.value);
            if sel.is_some() || valid.is_some() {
                if let Some((data, pv)) = sel {
                    if let Some(pv) = pv {
                        self.asm.r3(VAND, 30, data, pv);
                    } else {
                        self.asm.move_value(Bank::Q, 30, data);
                    }
                    if let Some(valid) = valid {
                        self.asm.r3(VAND, 30, 30, valid);
                    }
                } else {
                    self.asm.move_value(Bank::Q, 30, valid.unwrap());
                }
                self.asm.copy_to_x(Bank::Q, 4, 30, 0);
                self.asm.copy_to_x(Bank::Q, 5, 30, 1);
                self.asm.r3(ADD, 4, 4, 5);
                self.asm.r3(SUB, count, count, 4);
                if let Some((_, current)) = current {
                    self.asm.r3(VFADD, 31, current, arg);
                    self.asm.r3(VBSL, 30, 31, current);
                    self.asm.move_value(Bank::Q, current, 30);
                }
            } else {
                self.asm.add_imm(count, count, 2);
                if let Some((_, current)) = current {
                    self.asm.r3(VFADD, current, current, arg);
                }
            }
        }
    }

    fn update(&mut self, kind: AggregateKind, bank: Bank, count: Reg, current: Reg, argument: Reg) {
        match kind {
            AggregateKind::Sum | AggregateKind::Avg => {
                if bank == Bank::D {
                    self.asm.r3(FADD, 31, current, argument);
                    self.asm.cmp_zero(4);
                    self.asm.select(bank, current, 31, current, Cond::Ne);
                } else {
                    self.asm.r3(AND, 17, argument, 4);
                    self.asm.r3(ADD, current, current, 17);
                }
            }
            AggregateKind::Min | AggregateKind::Max => {
                if bank == Bank::D {
                    self.asm.copy_to_x(bank, 16, argument, 0);
                    self.asm.copy_to_x(bank, 17, current, 0);
                    order_key(&mut self.asm, 16, 6);
                    order_key(&mut self.asm, 17, 6);
                    self.asm.cmp(16, 17);
                } else {
                    self.asm.cmp(argument, current);
                }
                self.asm.mask(
                    17,
                    if kind == AggregateKind::Min {
                        Cond::Lt
                    } else {
                        Cond::Gt
                    },
                );
                self.asm.cmp_zero(count);
                self.asm.select(Bank::X, 17, 4, 17, Cond::Eq);
                self.asm.r3(AND, 17, 17, 4);
                self.asm.cmp_zero(17);
                self.asm.select(bank, current, argument, current, Cond::Ne);
            }
            AggregateKind::Count => unreachable!(),
        }
    }

    fn direct_slot(&mut self, layout: &TableLayout, keys: &[Value], lane: u32) {
        for (i, &key) in keys.iter().enumerate() {
            self.regs.unpin();
            let value = self.regs.value(&mut self.asm, key);
            self.asm
                .copy_to_x(self.regs.bank(key), 19 + i as Reg, value, lane);
        }
        self.asm.load(Bank::X, 23, 0, 24);
        self.asm.r3(ADD | (2 << 10), 22, 20, 19);
        self.asm.r3(
            ADD | ((layout.stride * 8).trailing_zeros() << 10),
            SLOT,
            23,
            22,
        );
        self.asm.load(Bank::X, 4, SLOT, 0);
        self.asm.low_bits(5, SELECTED, 1);
        self.asm.r3(OR, 4, 4, 5);
        self.asm.store(Bank::X, 4, SLOT, 0);
        self.asm.store(Bank::X, 19, SLOT, 8);
        self.asm.store(Bank::X, 20, SLOT, 16);
        self.asm.imm(5, 3);
        self.asm.store(Bank::X, 5, SLOT, 24);
    }

    fn group_slot(&mut self, layout: &TableLayout, keys: &[Value], lane: u32) {
        self.asm.mov(20, ZERO);
        self.asm.mov(21, ZERO);
        for (i, &key) in keys.iter().enumerate() {
            self.regs.unpin();
            let value = self.regs.value(&mut self.asm, key);
            let valid = self.regs.validity(&mut self.asm, key);
            let reg = 19 + i as Reg;
            self.asm.copy_to_x(self.regs.bank(key), reg, value, lane);
            if let Some(valid) = valid {
                self.asm.copy_to_x(self.regs.mask_bank(), 4, valid, lane);
                self.asm.r3(AND, reg, reg, 4);
                self.asm.low_bits(4, 4, 1);
                self.asm.r3(OR | (i as u32) << 10, 21, 21, 4);
            } else {
                self.asm.add_imm(21, 21, 1 << i);
            }
        }
        let base = 23;
        self.asm.load(Bank::X, base, 0, 24);
        let hashed = self.asm.label();
        let probe = self.asm.label();
        let advance = self.asm.label();
        let insert = self.asm.label();
        let init = self.asm.label();
        let found = self.asm.label();
        let stride_shift = (layout.stride * 8).trailing_zeros();
        let direct = layout.direct();
        if direct != 0 {
            self.asm.imm(4, 3);
            self.asm.cmp(21, 4);
            self.asm.b_cond(Cond::Ne, hashed);
            self.asm.imm(4, 4);
            self.asm.cmp(19, 4);
            self.asm.b_cond(Cond::Hs, hashed);
            self.asm.cmp(20, 4);
            self.asm.b_cond(Cond::Hs, hashed);
            self.asm.r3(ADD | (2 << 10), 22, 20, 19);
            self.asm.r3(ADD | (stride_shift << 10), SLOT, base, 22);
            self.asm.load(Bank::X, 4, SLOT, 0);
            self.asm.cbz(4, init);
            self.asm.b(found);
        }
        self.asm.bind(hashed);
        self.asm.addr(base, base, direct * layout.stride * 8);
        self.asm.imm(16, HASH_MULTIPLIER);
        self.asm.r3(MUL, 22, 20, 16);
        self.asm.r3(XOR, 22, 22, 19);
        self.asm.r3(XOR, 22, 22, 21);
        self.asm.r3(MUL, 22, 22, 16);
        self.asm.r3(LSRV, 22, 22, 26);
        self.asm.bind(probe);
        self.asm.r3(ADD | (stride_shift << 10), SLOT, base, 22);
        self.asm.load(Bank::X, 4, SLOT, 0);
        self.asm.cbz(4, insert);
        for (i, key) in [19, 20, 21].into_iter().enumerate() {
            self.asm.load(Bank::X, 4, SLOT, 8 * (i + 1));
            self.asm.cmp(4, key);
            self.asm.b_cond(Cond::Ne, advance);
        }
        self.asm.b(found);
        self.asm.bind(advance);
        self.asm.add_imm(22, 22, 1);
        self.asm.r3(AND, 22, 22, 25);
        self.asm.b(probe);
        self.asm.bind(insert);
        self.asm.add_imm(24, 24, 1);
        self.asm.bind(init);
        self.asm.imm(4, 1);
        self.asm.store(Bank::X, 4, SLOT, 0);
        self.asm.store(Bank::X, 19, SLOT, 8);
        self.asm.store(Bank::X, 20, SLOT, 16);
        self.asm.store(Bank::X, 21, SLOT, 24);
        self.asm.bind(found);
    }
}

fn order_key(asm: &mut Asm, value: Reg, scratch: Reg) {
    asm.asr(scratch, value, 63);
    asm.lsr(scratch, scratch, 1);
    asm.r3(XOR, value, value, scratch);
}
