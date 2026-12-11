use crate::analysis::Analysis;
use crate::enc::{Asm, Bank, Reg, SP};
use crate::ir::{Program, Type, Value};

pub(crate) const GPRS: &[Reg] = &[
    9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
];
pub(crate) const VREGS: &[Reg] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 8, 9, 10, 11,
    12, 13, 14, 15,
];

#[derive(Clone, Copy)]
struct Location {
    reg: Option<Reg>,
    spill: Option<usize>,
}

pub(crate) struct Allocator<'a> {
    program: &'a Program,
    analysis: &'a Analysis,
    next: Vec<usize>,
    locations: Vec<Location>,
    integer: [Option<usize>; 32],
    vector: [Option<usize>; 32],
    pinned_x: u32,
    pinned_v: u32,
    reserved_x: u32,
    reserved_v: u32,
    pub touched_x: u32,
    pub touched_v: u32,
    pub spills: usize,
    free_spills: Vec<usize>,
    simd: bool,
}

impl<'a> Allocator<'a> {
    pub fn new(
        program: &'a Program,
        analysis: &'a Analysis,
        simd: bool,
        reserved_x: u32,
        reserved_v: u32,
    ) -> Self {
        let size = program.nodes().len();
        Self {
            program,
            analysis,
            next: analysis.uses.iter().map(Vec::len).collect(),
            locations: vec![
                Location {
                    reg: None,
                    spill: None
                };
                size * 2
            ],
            integer: [None; 32],
            vector: [None; 32],
            pinned_x: 0,
            pinned_v: 0,
            touched_x: reserved_x,
            touched_v: reserved_v,
            reserved_x,
            reserved_v,
            spills: 0,
            free_spills: Vec::new(),
            simd,
        }
    }

    pub fn bank(&self, value: Value) -> Bank {
        if self.simd {
            Bank::Q
        } else if self.program.nodes()[value].ty == Type::F64 {
            Bank::D
        } else {
            Bank::X
        }
    }

    pub fn mask_bank(&self) -> Bank {
        if self.simd { Bank::Q } else { Bank::X }
    }

    pub fn unpin(&mut self) {
        self.pinned_x = 0;
        self.pinned_v = 0;
    }

    /// The loop's invariant register mask keeps these assignments out of the pool.
    pub fn bind_constant(&mut self, value: Value, reg: Reg, valid: Option<Reg>) {
        self.locations[value * 2].reg = Some(reg);
        self.locations[value * 2 + 1].reg = valid;
    }

    pub fn has_spilled_live(&self) -> bool {
        self.locations
            .iter()
            .any(|loc| loc.spill.is_some() && loc.reg.is_none())
    }

    pub fn spill_live(&mut self, asm: &mut Asm) {
        for (bank, owners) in [(Bank::X, &self.integer), (Bank::Q, &self.vector)] {
            for (reg, &id) in owners.iter().enumerate() {
                if let Some(id) = id
                    && self.locations[id].spill.is_none()
                {
                    let slot = spill_slot(&mut self.free_spills, &mut self.spills);
                    self.locations[id].spill = Some(slot);
                    asm.store(bank, reg as Reg, SP, slot * 16);
                }
            }
        }
        self.forget_registers();
    }

    pub fn forget_registers(&mut self) {
        for owners in [&mut self.integer, &mut self.vector] {
            for id in owners.iter_mut().filter_map(Option::take) {
                self.locations[id].reg = None;
            }
        }
        self.unpin();
    }

    pub fn value(&mut self, asm: &mut Asm, v: Value) -> Reg {
        self.acquire(asm, v * 2, self.bank(v))
    }

    pub fn validity(&mut self, asm: &mut Asm, v: Value) -> Option<Reg> {
        self.analysis.nullable[v].then(|| self.acquire(asm, v * 2 + 1, self.mask_bank()))
    }

    pub fn consume(&mut self, v: Value, at: usize) {
        let next = &mut self.next[v];
        if *next > 0 && self.analysis.uses[v][*next - 1] == at {
            *next -= 1;
        }
        if *next == 0 {
            self.release(v * 2, self.bank(v));
            self.release(v * 2 + 1, self.mask_bank());
        }
    }

    fn release(&mut self, id: usize, bank: Bank) {
        let loc = &mut self.locations[id];
        if let Some(slot) = loc.spill.take() {
            self.free_spills.push(slot);
        }
        if let Some(reg) = loc.reg.take() {
            let owners = if bank == Bank::X {
                &mut self.integer
            } else {
                &mut self.vector
            };
            owners[reg as usize] = None;
        }
    }

    fn acquire(&mut self, asm: &mut Asm, id: usize, bank: Bank) -> Reg {
        let (owners, pinned, reserved, touched, pool) = if bank == Bank::X {
            (
                &mut self.integer,
                &mut self.pinned_x,
                self.reserved_x,
                &mut self.touched_x,
                GPRS,
            )
        } else {
            (
                &mut self.vector,
                &mut self.pinned_v,
                self.reserved_v,
                &mut self.touched_v,
                VREGS,
            )
        };
        let reg = self.locations[id].reg.unwrap_or_else(|| {
            let usable = pool
                .iter()
                .copied()
                .filter(|&r| ((reserved | *pinned) >> r) & 1 == 0);
            let reg = usable
                .clone()
                .find(|&r| owners[r as usize].is_none())
                .unwrap_or_else(|| {
                    usable
                        .max_by_key(|&r| {
                            let v = owners[r as usize].unwrap() / 2;
                            self.analysis.uses[v][self.next[v] - 1]
                        })
                        .expect("instruction requires more registers than the allocator supports")
                });
            if let Some(evicted) = owners[reg as usize].replace(id) {
                let loc = &mut self.locations[evicted];
                loc.reg = None;
                if loc.spill.is_none() {
                    let slot = spill_slot(&mut self.free_spills, &mut self.spills);
                    asm.store(bank, reg, SP, slot * 16);
                    loc.spill = Some(slot);
                }
            }
            if let Some(slot) = self.locations[id].spill {
                asm.load(bank, reg, SP, slot * 16);
            }
            self.locations[id].reg = Some(reg);
            reg
        });
        *touched |= 1 << reg;
        *pinned |= 1 << reg;
        reg
    }
}

fn spill_slot(free_spills: &mut Vec<usize>, spills: &mut usize) -> usize {
    free_spills.pop().unwrap_or_else(|| {
        let slot = *spills;
        *spills += 1;
        slot
    })
}
