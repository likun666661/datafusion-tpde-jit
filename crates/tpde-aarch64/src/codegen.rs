//! Lower the row loop directly to machine words while assigning registers.
use crate::Error;
use crate::analysis::Analysis;
use crate::enc::*;
use crate::ir::{Aggregate, AggregateKind, Binary, Node, Op, Program, Sink, Type, Value};
use crate::mem::Executable;
use crate::regalloc::{Allocator, GPRS, VREGS};
use std::fmt;
use std::mem::{offset_of, size_of};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CodegenMode {
    Branchy,
    Branchless,
    #[default]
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
#[derive(Clone, Copy)]
pub struct RawInput {
    pub values: *const u8,
    pub validity: *const u8,
    pub value_offset: usize,
    pub null_offset: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RawOutput {
    pub values: *mut u64,
    pub validity: *mut u8,
}

#[repr(C)]
#[derive(Default)]
pub struct Args {
    pub inputs: *const RawInput,
    pub outputs: *const RawOutput,
    pub len: usize,
    pub state: *mut u64,
    pub mask: usize,
    pub shift: usize,
    pub start: usize,
    pub max_inserts: usize,
}

pub const HASH_MULTIPLIER: u64 = 0x9e3779b97f4a7c15;
pub const DIRECT_SIZE: usize = 16;
/// Grouped kernels return this bit with the first row that still needs processing.
pub const RESIZE_FLAG: usize = 1 << (usize::BITS - 1);
const STACK_INPUTS: usize = 16;
const ROW: Reg = 8;
const LEN: Reg = 7;
const CURSOR: Reg = 3;
const SELECTED: Reg = 3;
const SLOT: Reg = 2;
const TABLE: Reg = 23;
const INSERTS: Reg = 24;
const HASH_MASK: Reg = 25;
const HASH_SHIFT: Reg = 26;
const HASH_FACTOR: Reg = 27;
// The Args pointer is dead after loading the loop parameters.
const INSERT_LIMIT: Reg = 0;

pub struct CompiledKernel {
    _code: Option<Executable>,
    entry: unsafe extern "C" fn(*const Args) -> usize,
    stats: CompileStats,
    inputs: Vec<Option<Type>>,
    input_nulls: bool,
    outputs: Vec<bool>,
    layout: Option<TableLayout>,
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
        let layout = Self::layout(program, &analysis, true, !input_nulls)?;
        let (words, spill_slots) = emit(program, &analysis, effective_mode, layout.as_ref())?;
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
        Self::with_entry(program, input_nulls, entry, Some(code), stats, layout)
    }

    /// Bind an independently generated kernel to the same checked buffer interface.
    ///
    /// # Safety
    /// The caller retains the executable mapping through every use of the returned
    /// kernel. The function must follow the row-kernel ABI and uphold its bounds,
    /// aliasing and concurrency guarantees for any valid call on this program.
    /// A grouped entry must respect `start` and `max_inserts`, use the general slot
    /// layout, and return either the number of hash inserts or `RESIZE_FLAG | row`.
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
        let analysis = Analysis::new(program, input_nulls, false);
        let layout = Self::layout(program, &analysis, false, false)?;
        Self::with_entry(program, input_nulls, entry, None, stats, layout)
    }

    fn layout(
        program: &Program,
        analysis: &Analysis,
        native: bool,
        allow_shared: bool,
    ) -> Result<Option<TableLayout>, Error> {
        match program.sink() {
            Sink::Project(_) => Ok(None),
            Sink::Aggregate { keys, aggregates } => {
                let single_key = native && keys.len() == 1 && !analysis.nullable[keys[0]];
                let shared = allow_shared
                    && !keys.is_empty()
                    && keys
                        .iter()
                        .chain(aggregates.iter().map(|a| &a.value))
                        .all(|&v| !analysis.nullable[v]);
                TableLayout::new(program, keys, aggregates, shared, single_key).map(Some)
            }
        }
    }

    fn with_entry(
        program: &Program,
        input_nulls: bool,
        entry: unsafe extern "C" fn(*const Args) -> usize,
        code: Option<Executable>,
        stats: CompileStats,
        layout: Option<TableLayout>,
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
        Ok(Self {
            _code: code,
            entry,
            stats,
            inputs,
            input_nulls,
            outputs,
            layout,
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
        let mut values: Vec<_> = self
            .outputs
            .iter()
            .map(|_| Vec::<u64>::with_capacity(len))
            .collect();
        let mut validity: Vec<_> = self
            .outputs
            .iter()
            .map(|&valid| valid.then(|| vec![0; len.div_ceil(8)]))
            .collect();
        let empty = RawOutput {
            values: std::ptr::null_mut(),
            validity: std::ptr::null_mut(),
        };
        let mut stack = [empty; 2];
        let mut heap;
        let output = if values.len() <= stack.len() {
            &mut stack[..values.len()]
        } else {
            heap = vec![empty; values.len()];
            &mut heap
        };
        for ((v, b), raw) in values.iter_mut().zip(&mut validity).zip(output.iter_mut()) {
            *raw = RawOutput {
                values: v.as_mut_ptr(),
                validity: b.as_mut().map_or(std::ptr::null_mut(), Vec::as_mut_ptr),
            };
        }
        let out_len = self.call(inputs, len, |raw| {
            Ok(self.invoke(&Args {
                inputs: raw.as_ptr(),
                outputs: output.as_ptr(),
                len,
                ..Args::default()
            }))
        })?;
        assert!(out_len <= len, "projection returned too many rows");
        let len = out_len;
        for v in &mut values {
            // The kernel initialized the prefix it reported through the output pointer.
            unsafe { v.set_len(len) };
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
        AggregateTable::new(layout)
    }

    pub fn aggregate(
        &self,
        inputs: &[Input<'_>],
        len: usize,
        table: &mut AggregateTable,
    ) -> Result<(), Error> {
        let layout = self
            .layout
            .as_ref()
            .ok_or_else(|| Error("kernel has no aggregate state".into()))?;
        if len >= RESIZE_FLAG {
            return Err(Error("batch length exceeds the kernel limit".into()));
        }
        self.call(inputs, len, |raw| {
            table.adapt_layout(layout)?;
            let grouped = layout.keys != 0;
            let mut args = Args {
                inputs: raw.as_ptr(),
                len,
                ..Args::default()
            };
            loop {
                args.state = table.words.as_mut_ptr();
                if grouped {
                    args.mask = table.capacity - 1;
                    args.shift = table.shift() as usize;
                    args.max_inserts = table.insert_limit().saturating_sub(table.hash_count);
                }
                let result = self.invoke(&args);
                if result & RESIZE_FLAG == 0 {
                    table.hash_count += result;
                    return Ok(());
                }
                // The insertion that reached the limit has not modified its slot.
                table.hash_count += args.max_inserts;
                args.start = result & !RESIZE_FLAG;
                table.grow()?;
            }
        })
    }

    fn invoke(&self, args: &Args) -> usize {
        // The caller supplied checked buffers that remain live through this leaf call.
        unsafe { (self.entry)(args) }
    }

    fn call<T>(
        &self,
        inputs: &[Input<'_>],
        len: usize,
        run: impl FnOnce(&[RawInput]) -> Result<T, Error>,
    ) -> Result<T, Error> {
        static ALL_VALID: [u8; 1024] = [255; 1024];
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
        let mut stack = [dummy; STACK_INPUTS];
        let mut heap;
        let raw = if self.inputs.len() <= STACK_INPUTS {
            &mut stack[..self.inputs.len()]
        } else {
            heap = vec![dummy; self.inputs.len()];
            &mut heap
        };
        for (index, (slot, ty)) in raw.iter_mut().zip(&self.inputs).enumerate() {
            let Some(ty) = ty else {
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
            *slot = RawInput {
                values,
                validity,
                value_offset,
                null_offset,
            };
        }
        run(raw)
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
    shared: bool,
    single_key: bool,
    value_words: Vec<Option<usize>>,
}

impl TableLayout {
    fn new(
        program: &Program,
        keys: &[Value],
        aggregates: &[Aggregate],
        shared: bool,
        single_key: bool,
    ) -> Result<Self, Error> {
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
        let mut words = if shared {
            1 + keys.len()
        } else if keys.is_empty() {
            0
        } else {
            4
        };
        let value_words = values
            .iter()
            .map(|&(kind, _)| {
                if !shared {
                    words += 2;
                    Some(words - 1)
                } else if kind == AggregateKind::Count {
                    None
                } else {
                    words += 1;
                    Some(words - 1)
                }
            })
            .collect();
        Ok(Self {
            keys: keys.len(),
            stride: words.max(1).next_power_of_two(),
            values,
            shared,
            single_key,
            value_words,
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

    fn count_word(&self, i: usize) -> usize {
        if self.shared {
            0
        } else {
            self.value_words[i].unwrap() - 1
        }
    }

    fn state(&self, slot: &[u64], i: usize) -> (u64, u64) {
        (
            slot[self.count_word(i)],
            self.value_words[i].map_or(0, |word| slot[word]),
        )
    }

    fn key_validity(&self, slot: &[u64]) -> u64 {
        if self.shared || self.single_key {
            (1 << self.keys) - 1
        } else {
            slot[3]
        }
    }

    fn hash(&self, a: u64, b: u64, validity: u64) -> u64 {
        if self.single_key {
            return a.wrapping_mul(HASH_MULTIPLIER);
        }
        let mixed = a ^ b.wrapping_mul(HASH_MULTIPLIER);
        (if self.shared { mixed } else { mixed ^ validity }).wrapping_mul(HASH_MULTIPLIER)
    }
}

/// A partition-local accumulator. Hash state grows when a new group reaches the load limit.
pub struct AggregateTable {
    layout: TableLayout,
    words: TableWords,
    capacity: usize,
    hash_count: usize,
}

impl AggregateTable {
    fn new(layout: TableLayout) -> Result<Self, Error> {
        let capacity = if layout.keys == 0 { 1 } else { 16 };
        let words = TableWords::zeroed((capacity + layout.direct()) * layout.stride)?;
        Ok(Self {
            layout,
            words,
            capacity,
            hash_count: 0,
        })
    }

    /// Iterate the occupied slots in the table's physical layout.
    pub fn rows(&self) -> impl Iterator<Item = &[u64]> {
        self.words
            .as_slice()
            .chunks_exact(self.layout.stride)
            .filter(|slot| self.layout.keys == 0 || slot[0] != 0)
    }

    /// Decode a grouping key from a slot returned by `rows`.
    pub fn key(&self, slot: &[u64], key: usize) -> Option<i64> {
        assert!(key < self.layout.keys);
        (self.layout.key_validity(slot) & (1 << key) != 0).then_some(slot[key + 1] as i64)
    }

    /// Decode the count and raw accumulator bits for an aggregate in a slot.
    pub fn aggregate_state(&self, slot: &[u64], aggregate: usize) -> (u64, u64) {
        self.layout.state(slot, aggregate)
    }

    fn shift(&self) -> u32 {
        64 - self.capacity.trailing_zeros()
    }

    fn insert_limit(&self) -> usize {
        let limit = self.capacity / 4 * 3;
        if self.layout.shared && self.layout.keys == 1 {
            // 75% of 131,072 is 98,304. Allow one more thirty-second of the
            // compact table so the 100,000-key workload fits in 4 MiB.
            limit + self.capacity / 32
        } else {
            limit
        }
    }

    fn adapt_layout(&mut self, layout: &TableLayout) -> Result<(), Error> {
        if &self.layout == layout {
            return Ok(());
        }
        if !layout.shared
            && (!layout.single_key || self.layout.single_key)
            && self.layout.keys == layout.keys
            && self.layout.values == layout.values
        {
            let words = self.rebuild(layout, self.capacity)?;
            self.words = words;
            self.layout = layout.clone();
            return Ok(());
        }
        Err(Error(
            "aggregate table layout differs from the compiled kernel".into(),
        ))
    }

    fn grow(&mut self) -> Result<(), Error> {
        let capacity = self
            .capacity
            .checked_mul(2)
            .ok_or_else(|| Error("group table capacity overflow".into()))?;
        self.words = self.rebuild(&self.layout, capacity)?;
        self.capacity = capacity;
        Ok(())
    }

    fn rebuild(&self, layout: &TableLayout, capacity: usize) -> Result<TableWords, Error> {
        let stride = layout.stride;
        let direct = layout.direct();
        let size = capacity
            .checked_add(direct)
            .and_then(|n| n.checked_mul(stride))
            .ok_or_else(|| Error("group table size overflow".into()))?;
        let mut storage = TableWords::zeroed(size)?;
        let new = &mut storage.words[storage.start..];
        let same_layout = layout == &self.layout;
        for (index, slot) in self
            .words
            .as_slice()
            .chunks_exact(self.layout.stride)
            .enumerate()
        {
            if slot[0] == 0 {
                continue;
            }
            let validity = self.layout.key_validity(slot);
            let a = slot[1];
            let b = if self.layout.keys == 2 { slot[2] } else { 0 };
            let offset = if index < direct {
                index * stride
            } else {
                let hash = layout.hash(a, b, validity);
                let mut index = (hash >> (64 - capacity.trailing_zeros())) as usize;
                loop {
                    let offset = (index + direct) * stride;
                    if new[offset] == 0 {
                        break offset;
                    }
                    index = (index + 1) & (capacity - 1);
                }
            };
            let target = &mut new[offset..offset + stride];
            if same_layout {
                target.copy_from_slice(slot);
            } else {
                target[..4].copy_from_slice(&[1, a, b, validity]);
                for i in 0..layout.values.len() {
                    let (count, value) = self.layout.state(slot, i);
                    target[layout.count_word(i)] = count;
                    target[layout.value_words[i].unwrap()] = value;
                }
            }
        }
        Ok(storage)
    }
}

/// Pad the allocation so a 32- or 64-byte slot fits within an Apple Silicon cache line.
struct TableWords {
    words: Vec<u64>,
    start: usize,
}

impl TableWords {
    fn zeroed(size: usize) -> Result<Self, Error> {
        const ALIGNMENT: usize = 128;
        let capacity = size
            .checked_add(ALIGNMENT / size_of::<u64>() - 1)
            .ok_or_else(|| Error("group table size overflow".into()))?;
        let mut words = Vec::<u64>::new();
        words
            .try_reserve_exact(capacity)
            .map_err(|e| Error(format!("group table: {e}")))?;
        let start = words.as_ptr().align_offset(ALIGNMENT);
        words.resize(start + size, 0);
        Ok(Self { words, start })
    }

    fn as_slice(&self) -> &[u64] {
        &self.words[self.start..]
    }

    fn as_mut_ptr(&mut self) -> *mut u64 {
        self.words[self.start..].as_mut_ptr()
    }
}

struct Emitter<'a> {
    asm: Asm,
    regs: Allocator<'a>,
    program: &'a Program,
    analysis: &'a Analysis,
    mode: CodegenMode,
    simd: bool,
    layout: Option<&'a TableLayout>,
    globals: &'a [GlobalRegisters],
    resize: Option<Label>,
    invariants: LoopInvariants,
}

fn emit(
    program: &Program,
    analysis: &Analysis,
    mode: CodegenMode,
    layout: Option<&TableLayout>,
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
    let grouped = layout.is_some_and(|l| l.keys != 0);
    if let Some(l) = layout.filter(|l| l.keys != 0) {
        reserved_x |= (1 << 19) | (0b111111 << 22);
        if !l.single_key {
            reserved_x |= 1 << 20;
        }
        if !l.shared && !l.single_key {
            reserved_x |= 1 << 21;
        }
    }
    let mut asm = Asm::default();
    let resize = grouped.then(|| asm.label());
    let mut emitter = Emitter {
        asm,
        regs: Allocator::new(program, analysis, false, reserved_x, reserved_v),
        program,
        analysis,
        mode,
        simd: false,
        layout,
        globals: &globals,
        resize,
        invariants: LoopInvariants::default(),
    };
    emitter.asm.load(Bank::X, 1, 0, offset_of!(Args, inputs));
    emitter.asm.load(Bank::X, LEN, 0, offset_of!(Args, len));
    emitter.asm.load(Bank::X, ROW, 0, offset_of!(Args, start));
    match layout {
        None => {
            emitter.asm.mov(CURSOR, ZERO);
            emitter
                .asm
                .load(Bank::X, SLOT, 0, offset_of!(Args, outputs));
        }
        Some(l) if l.keys == 0 => {
            emitter.asm.load(Bank::X, SLOT, 0, offset_of!(Args, state));
            emitter.global_state(l, true);
        }
        Some(_) => {
            emitter.asm.load(Bank::X, TABLE, 0, offset_of!(Args, state));
            emitter.asm.mov(INSERTS, ZERO);
            emitter
                .asm
                .load(Bank::X, HASH_MASK, 0, offset_of!(Args, mask));
            emitter
                .asm
                .load(Bank::X, HASH_SHIFT, 0, offset_of!(Args, shift));
            emitter.asm.imm(HASH_FACTOR, HASH_MULTIPLIER);
            emitter
                .asm
                .load(Bank::X, INSERT_LIMIT, 0, offset_of!(Args, max_inserts));
        }
    }
    let mut used = RegisterUsage::default();
    emitter.loops([reserved_x, reserved_v], &mut used);
    let RegisterUsage {
        x: touched_x,
        v: touched_v,
        spills,
    } = used;
    match layout {
        None => emitter.asm.mov(0, CURSOR),
        Some(l) if l.keys == 0 => {
            emitter.global_state(l, false);
            emitter.asm.mov(0, ZERO);
        }
        Some(_) => {
            let done = emitter.asm.label();
            emitter.asm.mov(0, INSERTS);
            emitter.asm.b(done);
            emitter.asm.bind(resize.unwrap());
            emitter.asm.imm(4, RESIZE_FLAG as u64);
            emitter.asm.r3(OR, 0, ROW, 4);
            emitter.asm.bind(done);
        }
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

#[derive(Default)]
struct LoopInvariants {
    inputs: Vec<(usize, Reg)>,
    outputs: [Option<Reg>; 2],
    constants: Vec<(Value, Reg, Option<Reg>)>,
    reserved: [u32; 2],
}

fn take_register(pool: &[Reg], reserved: &mut u32, keep: usize) -> Option<Reg> {
    let mut free = pool.iter().copied().filter(|&r| *reserved & (1 << r) == 0);
    let first = free.next()?;
    if free.count() < keep {
        return None;
    }
    *reserved |= 1 << first;
    Some(first)
}

struct VectorAggregate {
    count: Option<Reg>,
    scalar_count: Reg,
    sum: [Option<Reg>; 4],
}

impl Emitter<'_> {
    fn loops(&mut self, reserved: [u32; 2], used: &mut RegisterUsage) {
        if self.mode == CodegenMode::NeonSimd {
            self.simd = true;
            let pressure = self.analysis.register_pressure(self.program, true);
            let mut vector_reserved = reserved;
            let (vectors, unroll) = self.vector_setup(&mut vector_reserved[1], pressure[1]);
            self.hoist(vector_reserved, pressure);
            if unroll {
                self.row_loop(&vectors, 4, used);
                for v in &vectors {
                    if let [Some(a), Some(b), Some(c), Some(d)] = v.sum {
                        self.asm.r3(VFADD, a, a, b);
                        self.asm.r3(VFADD, c, c, d);
                        self.asm.r3(VFADD, a, a, c);
                    }
                }
            }
            self.row_loop(&vectors, 1, used);
            for v in &vectors {
                if let Some(count) = v.count {
                    self.asm.copy_to_x(Bank::Q, 4, count, 0);
                    self.asm.copy_to_x(Bank::Q, 5, count, 1);
                    self.asm.r3(ADD, 4, 4, 5);
                    self.asm.r3(ADD, v.scalar_count, v.scalar_count, 4);
                } else {
                    // Global kernels always start at row zero.
                    self.asm.r3(ADD, v.scalar_count, v.scalar_count, ROW);
                }
                if let Some(sum) = v.sum[0] {
                    self.asm.r2(0x7e70d800, sum, sum); // faddp d, v.2d
                }
            }
        }
        self.simd = false;
        self.hoist(
            reserved,
            self.analysis.register_pressure(self.program, false),
        );
        self.row_loop(&[], 1, used);
    }

    fn vector_setup(
        &mut self,
        reserved: &mut u32,
        pressure: usize,
    ) -> (Vec<VectorAggregate>, bool) {
        let Sink::Aggregate { aggregates, .. } = self.program.sink() else {
            return (Vec::new(), false);
        };
        if !self.layout.unwrap().vector_global() {
            return (Vec::new(), false);
        }
        let mut vectors = Vec::with_capacity(aggregates.len());
        for (agg, &(scalar_count, value)) in aggregates.iter().zip(self.globals) {
            let count = if self.program.predicate().is_some() || self.analysis.nullable[agg.value] {
                let r = take_register(VREGS, reserved, 8).unwrap();
                self.asm.r3(VXOR, r, r, r);
                Some(r)
            } else {
                None
            };
            vectors.push(VectorAggregate {
                count,
                scalar_count,
                sum: [value.map(|(_, r)| r), None, None, None],
            });
        }
        let sums = vectors.iter().filter(|v| v.sum[0].is_some()).count();
        let free = VREGS.len() - reserved.count_ones() as usize;
        let unroll = aggregates.len() <= 2 && sums > 0 && free >= pressure.max(8) + 3 * sums;
        if unroll {
            for v in &mut vectors {
                if v.sum[0].is_some() {
                    for s in &mut v.sum[1..] {
                        let r = take_register(VREGS, reserved, 8).unwrap();
                        self.asm.r3(VXOR, r, r, r);
                        *s = Some(r);
                    }
                }
            }
        }
        (vectors, unroll)
    }

    fn hoist(&mut self, mut reserved: [u32; 2], pressure: [usize; 2]) {
        let mut invariants = LoopInvariants::default();
        let keep_x = if self.simd { 0 } else { pressure[0].max(8) };
        if let Sink::Project(projections) = self.program.sink() {
            for (i, reg) in invariants
                .outputs
                .iter_mut()
                .take(projections.len())
                .enumerate()
            {
                if let Some(r) = take_register(GPRS, &mut reserved[0], keep_x) {
                    self.asm.load(Bank::X, r, SLOT, i * size_of::<RawOutput>());
                    *reg = Some(r);
                }
            }
        }
        for (i, node) in self.program.nodes().iter().enumerate() {
            if invariants.inputs.len() == 8 {
                break;
            }
            if let Op::Input(index) = node.op
                && node.ty != Type::Bool
                && self.analysis.active(i)
                && !self.analysis.nullable[i]
                && !invariants.inputs.iter().any(|&(column, _)| column == index)
                && let Some(r) = take_register(GPRS, &mut reserved[0], keep_x)
            {
                self.asm.load(Bank::X, r, 1, index * size_of::<RawInput>());
                invariants.inputs.push((index, r));
            }
        }

        for (i, node) in self.program.nodes().iter().enumerate() {
            if let Op::Constant(bits) = node.op
                && self.analysis.active(i)
            {
                let bank = if self.simd {
                    Bank::Q
                } else if node.ty == Type::F64 {
                    Bank::D
                } else {
                    Bank::X
                };
                let mask_bank = if self.simd { Bank::Q } else { Bank::X };
                let mut next = reserved;
                let mut take = |bank| {
                    let b = usize::from(bank != Bank::X);
                    take_register(
                        if b == 0 { GPRS } else { VREGS },
                        &mut next[b],
                        pressure[b].max(8),
                    )
                };
                if let Some(r) = take(bank) {
                    let valid = if self.analysis.nullable[i] {
                        let Some(v) = take(mask_bank) else { continue };
                        self.constant(mask_bank, v, 0);
                        Some(v)
                    } else {
                        None
                    };
                    self.constant(bank, r, bits.unwrap_or(0));
                    invariants.constants.push((i, r, valid));
                    reserved = next;
                }
            }
        }
        invariants.reserved = reserved;
        self.invariants = invariants;
    }

    fn vector_offset(&self) -> Reg {
        if self.resize.is_some() { SELECTED } else { 0 }
    }

    fn row_loop(&mut self, vectors: &[VectorAggregate], bodies: u32, used: &mut RegisterUsage) {
        let head = self.asm.label();
        let next = self.asm.label();
        let exit = self.asm.label();
        let step = if self.simd { 2 } else { 1 };
        self.asm.bind(head);
        let guard = step * bodies - 1;
        if guard != 0 {
            self.asm.add_imm(4, ROW, guard);
            self.asm.cmp(4, LEN);
        } else {
            self.asm.cmp(ROW, LEN);
        }
        self.asm.b_cond(Cond::Hs, exit);
        for i in 0..bodies {
            let [x, v] = self.invariants.reserved;
            self.regs = Allocator::new(self.program, self.analysis, self.simd, x, v);
            for &(constant, reg, valid) in &self.invariants.constants {
                self.regs.bind_constant(constant, reg, valid);
            }
            if self.simd {
                self.asm.lsl(self.vector_offset(), ROW, 3);
            }
            self.row_body(vectors, i as usize, next);
            used.record(&self.regs);
            if i + 1 < bodies {
                self.asm.add_imm(ROW, ROW, step);
            }
        }
        self.asm.bind(next);
        self.asm.add_imm(ROW, ROW, step);
        self.asm.b(head);
        self.asm.bind(exit);
    }

    fn row_body(&mut self, vectors: &[VectorAggregate], accumulator: usize, next: Label) {
        for (i, node) in self.program.nodes().iter().copied().enumerate() {
            if !self.analysis.active(i) {
                continue;
            }
            if self
                .invariants
                .constants
                .iter()
                .any(|&(constant, _, _)| constant == i)
            {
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
                if self.simd && self.layout.unwrap().vector_global() {
                    self.vector_global(aggregates, vectors, accumulator);
                } else {
                    self.aggregate(self.layout.unwrap(), keys, aggregates);
                }
            }
        }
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
            Op::Binary(op, lhs, rhs) => {
                let ty = self.program.nodes()[lhs].ty;
                if ty == Type::F64
                    && op != Binary::BitEq
                    && float_constant(self.program.nodes()[rhs])
                {
                    self.compare_float_constant(op, d, a, b);
                } else if ty == Type::F64
                    && op != Binary::BitEq
                    && float_constant(self.program.nodes()[lhs])
                {
                    self.compare_float_constant(reverse_comparison(op), d, b, a);
                } else {
                    self.compare(op, ty, d, a, b);
                }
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
        if let Some(&(_, base)) = self
            .invariants
            .inputs
            .iter()
            .find(|&&(column, _)| column == index)
        {
            let offset = if self.simd { self.vector_offset() } else { ROW };
            self.asm.indexed(true, bank, d, base, offset);
            return;
        }
        self.asm.addr(4, 1, index * size_of::<RawInput>());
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
        } else {
            let offset = if self.simd { self.vector_offset() } else { ROW };
            self.asm.indexed(true, bank, d, 17, offset);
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

    fn compare_float_constant(&mut self, op: Binary, d: Reg, a: Reg, b: Reg) {
        let less = matches!(op, Binary::Lt | Binary::Le);
        let equality = matches!(op, Binary::Eq | Binary::Ne);
        if self.simd {
            if equality {
                self.asm.r3(VFCEQ, d, a, b);
                if op == Binary::Ne {
                    self.asm.not(Bank::Q, d, d);
                }
                return;
            }
            let instruction = if matches!(op, Binary::Lt | Binary::Gt) {
                VFCGT
            } else {
                VFCGE
            };
            let (lhs, rhs) = if less { (b, a) } else { (a, b) };
            self.asm.r3(instruction, d, lhs, rhs);
            // IEEE comparison collapses signed zero. Restore the total order for
            // the unordered lanes using the sign of the original NaN payload.
            self.asm.r3(VFCEQ, 30, a, a);
            self.asm
                .r2(if less { 0x4f410400 } else { VCGE_ZERO }, 31, a);
            self.asm.r3(VBIC, 31, 31, 30);
            self.asm.r3(VOR, d, d, 31);
            return;
        }
        let cond = match op {
            Binary::Eq => Cond::Eq,
            Binary::Ne => Cond::Ne,
            Binary::Lt => Cond::Mi,
            Binary::Le => Cond::Ls,
            Binary::Gt => Cond::Gt,
            Binary::Ge => Cond::Ge,
            _ => unreachable!(),
        };
        self.asm.fcmp(a, b);
        self.asm.mask(d, cond);
        if equality {
            return;
        }
        if self.mode == CodegenMode::Branchy {
            let done = self.asm.label();
            self.asm.b_cond(Cond::Vc, done);
            self.asm.copy_to_x(Bank::D, 4, a, 0);
            self.asm.asr(d, 4, 63);
            if !less {
                self.asm.not(Bank::X, d, d);
            }
            self.asm.bind(done);
        } else {
            self.asm.copy_to_x(Bank::D, 4, a, 0);
            self.asm.asr(4, 4, 63);
            if less {
                self.asm.select(Bank::X, d, d, 4, Cond::Vc);
            } else {
                self.asm.select_invert(d, d, 4, Cond::Vc);
            }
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
                let base = self.output_base(i);
                self.asm
                    .indexed(false, Bank::Q, reg, base, self.vector_offset());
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
                let base = self.output_base(i);
                if self.simd {
                    self.asm.copy_to_x(bank, 6, reg, lane);
                    self.asm.indexed(false, Bank::X, 6, base, CURSOR);
                } else {
                    self.asm.indexed(false, bank, reg, base, CURSOR);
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

    fn output_base(&mut self, i: usize) -> Reg {
        if let Some(r) = self.invariants.outputs.get(i).copied().flatten() {
            r
        } else {
            self.asm.load(Bank::X, 4, SLOT, i * size_of::<RawOutput>());
            4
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

    fn global_state(&mut self, layout: &TableLayout, load: bool) {
        for (i, &(count, value)) in self.globals.iter().enumerate() {
            let offset = layout.count_word(i) * 8;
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

    fn aggregate(&mut self, layout: &TableLayout, keys: &[Value], aggregates: &[Aggregate]) {
        let predicate = self
            .program
            .predicate()
            .filter(|_| self.mode != CodegenMode::Branchy);
        let grouped = !keys.is_empty();
        let spilled_lanes =
            self.simd && grouped && predicate.is_some() && self.regs.has_spilled_live();
        if spilled_lanes {
            self.regs.spill_live(&mut self.asm);
        }
        for lane in 0..if self.simd { 2 } else { 1 } {
            let done = self.asm.label();
            self.regs.unpin();
            if let Some(p) = predicate {
                self.predicate_mask(p, SELECTED, lane);
                if grouped {
                    // Only grouped sinks need to suppress probes and insertion for rejected rows.
                    self.asm.cbz(SELECTED, done);
                }
            } else if !grouped {
                self.asm.not(Bank::X, SELECTED, ZERO);
            }
            if grouped {
                self.group_slot(layout, keys, lane);
                if layout.shared {
                    self.asm.mov(5, 4); // group_slot leaves the existing shared count in x4
                } else {
                    // The predicate has already been checked before probing.
                    self.asm.not(Bank::X, SELECTED, ZERO);
                }
            }

            for (i, agg) in aggregates.iter().enumerate() {
                if layout.shared && agg.kind == AggregateKind::Count {
                    continue;
                }
                self.regs.unpin();
                let v = self.regs.value(&mut self.asm, agg.value);
                if !layout.shared {
                    if let Some(valid) = self.regs.validity(&mut self.asm, agg.value) {
                        self.asm.copy_to_x(self.regs.mask_bank(), 4, valid, lane);
                        self.asm.r3(AND, 4, 4, SELECTED);
                    } else {
                        self.asm.mov(4, SELECTED);
                    }
                }
                let count_offset = layout.count_word(i) * 8;
                let value_offset = layout.value_words[i].unwrap() * 8;
                let bank = if layout.values[i].1 == Type::F64 {
                    Bank::D
                } else {
                    Bank::X
                };
                let (count, current) = if grouped {
                    if !layout.shared {
                        self.asm.load(Bank::X, 5, SLOT, count_offset);
                    }
                    let current = if bank == Bank::D { 30 } else { 6 };
                    if agg.kind != AggregateKind::Count {
                        self.asm.load(bank, current, SLOT, value_offset);
                    }
                    (5, current)
                } else {
                    let (count, value) = self.globals[i];
                    (count, value.map_or(ZERO, |(_, r)| r))
                };
                if agg.kind != AggregateKind::Count {
                    let argument = if !self.simd {
                        v
                    } else if bank == Bank::D {
                        if lane == 0 {
                            v
                        } else {
                            self.asm.dup_d(31, v, lane);
                            31
                        }
                    } else {
                        self.asm.copy_to_x(Bank::Q, 16, v, lane);
                        16
                    };
                    self.update(agg.kind, bank, count, current, argument, !layout.shared);
                }
                if !layout.shared {
                    self.asm.r3(SUB, count, count, 4);
                    if grouped {
                        self.asm.store(Bank::X, count, SLOT, count_offset);
                    }
                }
                if grouped && agg.kind != AggregateKind::Count {
                    self.asm.store(bank, current, SLOT, value_offset);
                }
            }
            if layout.shared {
                self.asm.add_imm(5, 5, 1);
                self.asm.store(Bank::X, 5, SLOT, 0);
            }
            self.asm.bind(done);
            if spilled_lanes {
                // A rejected lane skipped its reloads. The next lane must read
                // from the same spill homes regardless of the branch outcome.
                self.regs.forget_registers();
            }
        }
    }

    fn vector_global(
        &mut self,
        aggregates: &[Aggregate],
        vectors: &[VectorAggregate],
        accumulator: usize,
    ) {
        for (agg, state) in aggregates.iter().zip(vectors) {
            self.regs.unpin();
            let arg = state.sum[accumulator].map(|_| self.regs.value(&mut self.asm, agg.value));
            if let Some(count) = state.count {
                let valid = self.regs.validity(&mut self.asm, agg.value);
                let mut mask = if let Some(p) = self.program.predicate() {
                    let data = self.regs.value(&mut self.asm, p);
                    if let Some(pv) = self.regs.validity(&mut self.asm, p) {
                        self.asm.r3(VAND, 30, data, pv);
                        Some(30)
                    } else {
                        Some(data)
                    }
                } else {
                    None
                };
                if let (Some(sel), Some(valid)) = (mask, valid) {
                    self.asm.r3(VAND, 30, sel, valid);
                    mask = Some(30);
                }
                let mask = mask.or(valid).unwrap();
                self.asm.r3(VSUB, count, count, mask);
                if let Some((current, arg)) = state.sum[accumulator].zip(arg) {
                    self.asm.r3(VFADD, 31, current, arg);
                    if mask != 30 {
                        self.asm.move_value(Bank::Q, 30, mask);
                    }
                    self.asm.r3(VBSL, 30, 31, current);
                    self.asm.move_value(Bank::Q, current, 30);
                }
            } else if let Some((current, arg)) = state.sum[accumulator].zip(arg) {
                self.asm.r3(VFADD, current, current, arg);
            }
        }
    }

    fn update(
        &mut self,
        kind: AggregateKind,
        bank: Bank,
        count: Reg,
        current: Reg,
        argument: Reg,
        masked: bool,
    ) {
        match kind {
            AggregateKind::Sum | AggregateKind::Avg => {
                if !masked {
                    self.asm.r3(
                        if bank == Bank::D { FADD } else { ADD },
                        current,
                        current,
                        argument,
                    );
                } else if bank == Bank::D {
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
                if !masked {
                    self.asm.not(Bank::X, 4, ZERO);
                }
                self.asm.select(Bank::X, 17, 4, 17, Cond::Eq);
                if masked {
                    self.asm.r3(AND, 17, 17, 4);
                }
                self.asm.cmp_zero(17);
                self.asm.select(bank, current, argument, current, Cond::Ne);
            }
            AggregateKind::Count => unreachable!(),
        }
    }

    fn group_slot(&mut self, layout: &TableLayout, keys: &[Value], lane: u32) {
        let track_validity = !layout.shared && !layout.single_key;
        if keys.len() == 1 && track_validity {
            self.asm.mov(20, ZERO);
        }
        if track_validity {
            self.asm.mov(21, ZERO);
        }
        for (i, &key) in keys.iter().enumerate() {
            self.regs.unpin();
            let value = self.regs.value(&mut self.asm, key);
            let reg = 19 + i as Reg;
            self.asm.copy_to_x(self.regs.bank(key), reg, value, lane);
            if track_validity {
                if let Some(valid) = self.regs.validity(&mut self.asm, key) {
                    self.asm.copy_to_x(self.regs.mask_bank(), 4, valid, lane);
                    self.asm.r3(AND, reg, reg, 4);
                    self.asm.low_bits(4, 4, 1);
                    self.asm.r3(OR | (i as u32) << 10, 21, 21, 4);
                } else {
                    self.asm.add_imm(21, 21, 1 << i);
                }
            }
        }
        let hashed = self.asm.label();
        let probe = self.asm.label();
        let advance = self.asm.label();
        let insert = self.asm.label();
        let init = self.asm.label();
        let found = self.asm.label();
        let stride_shift = (layout.stride * 8).trailing_zeros();
        let direct = layout.direct();
        if direct != 0 {
            if track_validity {
                self.asm.cmp_imm(21, 3);
                self.asm.b_cond(Cond::Ne, hashed);
            }
            self.asm.r3(OR, 4, 19, 20);
            self.asm.cmp_imm(4, 4);
            self.asm.b_cond(Cond::Hs, hashed);
            self.asm.r3(ADD | (2 << 10), 22, 20, 19);
            self.asm.r3(ADD | (stride_shift << 10), SLOT, TABLE, 22);
            self.asm.load(Bank::X, 4, SLOT, 0);
            self.asm.cbz(4, init);
            self.asm.b(found);
        }
        self.asm.bind(hashed);
        let base = if direct == 0 {
            TABLE
        } else {
            self.asm.addr(17, TABLE, direct * layout.stride * 8);
            17
        };
        let mixed = if layout.single_key {
            19
        } else {
            self.asm.r3(MUL, 22, 20, HASH_FACTOR);
            self.asm.r3(XOR, 22, 22, 19);
            if track_validity {
                self.asm.r3(XOR, 22, 22, 21);
            }
            22
        };
        self.asm.r3(MUL, 22, mixed, HASH_FACTOR);
        self.asm.r3(LSRV, 22, 22, HASH_SHIFT);
        self.asm.bind(probe);
        self.asm.r3(ADD | (stride_shift << 10), SLOT, base, 22);
        self.asm.load(Bank::X, 4, SLOT, 0);
        self.asm.cbz(4, insert);
        let key_words = if track_validity { 3 } else { keys.len() };
        for i in 0..key_words {
            self.asm.load(Bank::X, 5, SLOT, 8 * (i + 1));
            self.asm.cmp(5, 19 + i as Reg);
            if i + 1 == key_words {
                self.asm.b_cond(Cond::Eq, found);
            } else {
                self.asm.b_cond(Cond::Ne, advance);
            }
        }
        self.asm.bind(advance);
        self.asm.add_imm(22, 22, 1);
        self.asm.r3(AND, 22, 22, HASH_MASK);
        self.asm.b(probe);
        self.asm.bind(insert);
        let room = self.asm.label();
        self.asm.cmp(INSERTS, INSERT_LIMIT);
        self.asm.b_cond(Cond::Ne, room);
        if lane != 0 {
            self.asm.add_imm(ROW, ROW, lane);
        }
        self.asm.b(self.resize.unwrap());
        self.asm.bind(room);
        self.asm.add_imm(INSERTS, INSERTS, 1);
        self.asm.bind(init);
        self.asm.store(Bank::X, 19, SLOT, 8);
        if key_words >= 2 {
            self.asm.store(Bank::X, 20, SLOT, 16);
        }
        if track_validity {
            self.asm.store(Bank::X, 21, SLOT, 24);
        }
        if !layout.shared {
            self.asm.imm(4, 1);
            self.asm.store(Bank::X, 4, SLOT, 0);
        }
        self.asm.bind(found);
    }
}

fn order_key(asm: &mut Asm, value: Reg, scratch: Reg) {
    asm.asr(scratch, value, 63);
    asm.lsr(scratch, scratch, 1);
    asm.r3(XOR, value, value, scratch);
}

fn float_constant(node: Node) -> bool {
    matches!(node.op, Op::Constant(Some(bits)) if !f64::from_bits(bits).is_nan())
}

fn reverse_comparison(op: Binary) -> Binary {
    match op {
        Binary::Lt => Binary::Gt,
        Binary::Le => Binary::Ge,
        Binary::Gt => Binary::Lt,
        Binary::Ge => Binary::Le,
        _ => op,
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;
    use crate::ir::Builder;

    fn inputs<'a>(keys: &'a [i64], values: &'a [f64]) -> [Input<'a>; 2] {
        [
            Input {
                values: InputValues::I64(keys),
                validity: None,
            },
            Input {
                values: InputValues::F64(values),
                validity: None,
            },
        ]
    }

    #[test]
    fn grouped_resize_resumes_each_lane_from_16_to_131072_mid_batch() {
        const GROUPS: usize = 100_000;
        let mut b = Builder::default();
        let key = b.input(0, Type::I64);
        let value = b.input(1, Type::F64);
        let program = b.finish(
            None,
            Sink::Aggregate {
                keys: vec![key],
                aggregates: vec![
                    Aggregate {
                        kind: AggregateKind::Sum,
                        value,
                    },
                    Aggregate {
                        kind: AggregateKind::Count,
                        value,
                    },
                ],
            },
        );

        for mode in [
            CodegenMode::Branchy,
            CodegenMode::Branchless,
            CodegenMode::NeonSimd,
        ] {
            let kernel = CompiledKernel::compile(&program, mode, false).unwrap();
            for prefix in [0, 1] {
                // The 13th distinct key lands on lane 0, or on lane 1 after a duplicate.
                let mut keys = vec![-50_000; prefix];
                keys.extend(-50_000..50_000);
                let values = vec![1.5; keys.len()];
                let mut table = kernel.aggregate_table().unwrap();
                assert_eq!(table.capacity, 16);
                kernel
                    .aggregate(&inputs(&keys, &values), keys.len(), &mut table)
                    .unwrap();
                assert_eq!(table.capacity, 131_072);
                assert_eq!(table.hash_count, GROUPS);
                assert_eq!(
                    std::mem::size_of_val(table.words.as_slice()),
                    4 * 1024 * 1024
                );
                assert_eq!(table.words.as_slice().as_ptr().align_offset(128), 0);

                // Another full batch of existing keys must not reserve or grow the table.
                let keys: Vec<_> = (-50_000..50_000).rev().collect();
                kernel
                    .aggregate(&inputs(&keys, &vec![0.5; GROUPS]), GROUPS, &mut table)
                    .unwrap();
                assert_eq!(table.capacity, 131_072);
                let mut seen = vec![false; GROUPS];
                for slot in table.rows() {
                    let i = (table.key(slot, 0).unwrap() + 50_000) as usize;
                    assert!(!std::mem::replace(&mut seen[i], true));
                    let extra = if i == 0 { prefix } else { 0 };
                    assert_eq!(
                        table.aggregate_state(slot, 0),
                        (2 + extra as u64, (2.0 + 1.5 * extra as f64).to_bits())
                    );
                    assert_eq!(table.aggregate_state(slot, 1).0, 2 + extra as u64);
                }
                assert!(seen.into_iter().all(|x| x));
            }
            let mut table = kernel.aggregate_table().unwrap();
            let keys: Vec<_> = (0..13).collect();
            kernel
                .aggregate(&inputs(&keys, &[3.0; 13]), 13, &mut table)
                .unwrap();
            assert_eq!(table.capacity, 32);
            assert_eq!(table.rows().count(), 13);
            assert!(
                table
                    .rows()
                    .all(|s| table.aggregate_state(s, 0) == (1, 3.0_f64.to_bits()))
            );
        }
    }

    #[test]
    fn selectivity_global_loops_only_branch_on_row_bounds() {
        let mut b = Builder::default();
        let x = b.input(0, Type::F64);
        let y = b.input(1, Type::F64);
        let p1 = b.input(2, Type::F64);
        let p2 = b.input(3, Type::F64);
        let half = b.constant(Type::F64, Some(0.5_f64.to_bits()));
        let lo = b.binary(Binary::Gt, p1, half);
        let hi = b.binary(Binary::Le, p2, half);
        let predicate = b.binary(Binary::And, lo, hi);
        let sum = b.binary(Binary::Mul, x, y);
        let program = b.finish(
            Some(predicate),
            Sink::Aggregate {
                keys: vec![],
                aggregates: vec![Aggregate {
                    kind: AggregateKind::Sum,
                    value: sum,
                }],
            },
        );
        let analysis = Analysis::new(&program, false, false);
        let layout = CompiledKernel::layout(&program, &analysis, true, true)
            .unwrap()
            .unwrap();
        for (mode, loop_count) in [(CodegenMode::Branchless, 1), (CodegenMode::NeonSimd, 3)] {
            let (words, _) = emit(&program, &analysis, mode, Some(&layout)).unwrap();
            let mut bounds = 0;
            let mut vector_counts = 0;
            for word in words {
                assert_ne!(word & 0x7e000000, 0x34000000, "CBZ/CBNZ");
                assert_ne!(word & 0x7e000000, 0x36000000, "TBZ/TBNZ");
                if word & 0xff000000 == 0x54000000 {
                    assert_eq!(word & 0xf, Cond::Hs as u32);
                    bounds += 1;
                }
                if word & 0xffe0fc00 == VSUB {
                    vector_counts += 1;
                }
            }
            assert_eq!(bounds, loop_count);
            assert_eq!(
                vector_counts,
                if mode == CodegenMode::NeonSimd { 5 } else { 0 }
            );
        }
    }
}
