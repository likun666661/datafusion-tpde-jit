//! Instruction encodings from the A64 base and SIMD instruction sets.
use crate::Error;

pub(crate) type Reg = u8;
pub(crate) const ZERO: Reg = 31;
pub(crate) const SP: Reg = 31;

pub(crate) const ADD: u32 = 0x8b000000;
pub(crate) const SUB: u32 = 0xcb000000;
pub(crate) const MUL: u32 = 0x9b007c00;
pub(crate) const SDIV: u32 = 0x9ac00c00;
pub(crate) const AND: u32 = 0x8a000000;
pub(crate) const OR: u32 = 0xaa000000;
pub(crate) const XOR: u32 = 0xca000000;
pub(crate) const BIC: u32 = 0x8a200000;
pub(crate) const LSLV: u32 = 0x9ac02000;
pub(crate) const LSRV: u32 = 0x9ac02400;
pub(crate) const FADD: u32 = 0x1e602800;
pub(crate) const FSUB: u32 = 0x1e603800;
pub(crate) const FMUL: u32 = 0x1e600800;
pub(crate) const FDIV: u32 = 0x1e601800;
pub(crate) const VADD: u32 = 0x4ee08400;
pub(crate) const VSUB: u32 = 0x6ee08400;
pub(crate) const VFADD: u32 = 0x4e60d400;
pub(crate) const VFSUB: u32 = 0x4ee0d400;
pub(crate) const VFMUL: u32 = 0x6e60dc00;
pub(crate) const VFDIV: u32 = 0x6e60fc00;
pub(crate) const VFCGT: u32 = 0x6ee0e400;
pub(crate) const VFCGE: u32 = 0x6e60e400;
pub(crate) const VFCEQ: u32 = 0x4e60e400;
pub(crate) const VCGT: u32 = 0x4ee03400;
pub(crate) const VCGE: u32 = 0x4ee03c00;
pub(crate) const VCEQ: u32 = 0x6ee08c00;
pub(crate) const VAND: u32 = 0x4e201c00;
pub(crate) const VOR: u32 = 0x4ea01c00;
pub(crate) const VXOR: u32 = 0x6e201c00;
pub(crate) const VBIC: u32 = 0x4e601c00;
pub(crate) const VCGE_ZERO: u32 = 0x6ee08800;
pub(crate) const VBSL: u32 = 0x6e601c00;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bank {
    X,
    D,
    Q,
}

#[derive(Clone, Copy)]
pub(crate) enum Cond {
    Eq = 0,
    Ne = 1,
    Hs = 2,
    Mi = 4,
    Vc = 7,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
}

#[derive(Clone, Copy)]
pub(crate) struct Label(usize);

#[derive(Default)]
pub(crate) struct Asm {
    pub words: Vec<u32>,
    labels: Vec<Option<usize>>,
    patches: Vec<(usize, Label, u32, u32)>,
}

impl Asm {
    pub fn word(&mut self, word: u32) {
        self.words.push(word);
    }

    pub fn r2(&mut self, base: u32, d: Reg, n: Reg) {
        self.word(base | u32::from(n) << 5 | u32::from(d));
    }

    pub fn r3(&mut self, base: u32, d: Reg, n: Reg, m: Reg) {
        self.r2(base | u32::from(m) << 16, d, n);
    }

    pub fn mov(&mut self, d: Reg, n: Reg) {
        self.r3(OR, d, ZERO, n);
    }

    pub fn imm(&mut self, d: Reg, value: u64) {
        self.word(0xd2800000 | ((value as u32 & 0xffff) << 5) | u32::from(d));
        for i in 1..4 {
            let part = (value >> (i * 16)) as u32 & 0xffff;
            if part != 0 {
                self.word(0xf2800000 | (i << 21) | (part << 5) | u32::from(d));
            }
        }
    }

    pub fn add_imm(&mut self, d: Reg, n: Reg, amount: u32) {
        assert!(amount < 4096);
        self.r2(0x91000000 | (amount << 10), d, n);
    }

    pub fn addr(&mut self, d: Reg, n: Reg, amount: usize) {
        if amount < 4096 {
            self.add_imm(d, n, amount as u32);
        } else {
            let scratch = if n == 16 { 17 } else { 16 };
            self.imm(scratch, amount as u64);
            self.r3(if n == SP { 0x8b206000 } else { ADD }, d, n, scratch);
        }
    }

    pub fn sub_imm(&mut self, d: Reg, n: Reg, amount: u32) {
        assert!(amount < 4096);
        self.r2(0xd1000000 | (amount << 10), d, n);
    }

    pub fn lsr(&mut self, d: Reg, n: Reg, amount: u8) {
        self.r2(0xd340fc00 | u32::from(amount) << 16, d, n);
    }

    pub fn asr(&mut self, d: Reg, n: Reg, amount: u8) {
        self.r2(0x9340fc00 | u32::from(amount) << 16, d, n);
    }

    pub fn low_bits(&mut self, d: Reg, n: Reg, count: u8) {
        self.r2(0xd3400000 | u32::from(count - 1) << 10, d, n);
    }

    pub fn cmp(&mut self, n: Reg, m: Reg) {
        self.r3(0xeb000000, ZERO, n, m);
    }

    pub fn cmp_zero(&mut self, n: Reg) {
        self.cmp_imm(n, 0);
    }

    pub fn cmp_imm(&mut self, n: Reg, amount: u32) {
        assert!(amount < 4096);
        self.r2(0xf1000000 | (amount << 10), ZERO, n);
    }

    pub fn fcmp(&mut self, n: Reg, m: Reg) {
        self.r3(0x1e602000, 0, n, m);
    }

    pub fn mask(&mut self, d: Reg, cond: Cond) {
        self.r3(0xda800000 | (((cond as u32) ^ 1) << 12), d, ZERO, ZERO);
    }

    pub fn select(&mut self, bank: Bank, d: Reg, yes: Reg, no: Reg, cond: Cond) {
        let op = match bank {
            Bank::X => 0x9a800000,
            Bank::D => 0x1e600c00,
            Bank::Q => unreachable!(),
        };
        self.r3(op | (cond as u32) << 12, d, yes, no);
    }

    pub fn select_invert(&mut self, d: Reg, yes: Reg, no: Reg, cond: Cond) {
        self.r3(0xda800000 | (cond as u32) << 12, d, yes, no);
    }

    pub fn move_value(&mut self, bank: Bank, d: Reg, n: Reg) {
        match bank {
            Bank::X => self.mov(d, n),
            Bank::D => self.r2(0x1e604000, d, n),
            Bank::Q => self.r3(VOR, d, n, n),
        }
    }

    pub fn not(&mut self, bank: Bank, d: Reg, n: Reg) {
        match bank {
            Bank::X => self.r3(0xaa200000, d, ZERO, n),
            Bank::Q => self.r2(0x6e205800, d, n),
            Bank::D => unreachable!(),
        }
    }

    pub fn copy_from_x(&mut self, bank: Bank, d: Reg, n: Reg) {
        match bank {
            Bank::X => self.mov(d, n),
            Bank::D => self.r2(0x9e670000, d, n),
            Bank::Q => self.r2(0x4e080c00, d, n),
        }
    }

    pub fn copy_to_x(&mut self, bank: Bank, d: Reg, n: Reg, lane: u32) {
        match bank {
            Bank::X => self.mov(d, n),
            Bank::D => self.r2(0x9e660000, d, n),
            Bank::Q => self.r2(0x4e083c00 | (lane << 20), d, n),
        }
    }

    pub fn insert_lane(&mut self, d: Reg, n: Reg, lane: u32) {
        self.r2(0x4e081c00 | (lane << 20), d, n);
    }

    pub fn dup_d(&mut self, d: Reg, n: Reg, lane: u32) {
        self.r2(0x5e080400 | (lane << 20), d, n);
    }

    pub fn lsl(&mut self, d: Reg, n: Reg, shift: u8) {
        assert!((1..64).contains(&shift));
        self.r2(
            0xd3400000 | (u32::from(64 - shift) << 16) | (u32::from(63 - shift) << 10),
            d,
            n,
        );
    }

    pub fn load(&mut self, bank: Bank, d: Reg, n: Reg, offset: usize) {
        self.mem(true, bank, d, n, offset);
    }

    pub fn store(&mut self, bank: Bank, d: Reg, n: Reg, offset: usize) {
        self.mem(false, bank, d, n, offset);
    }

    fn mem(&mut self, load: bool, bank: Bank, d: Reg, n: Reg, offset: usize) {
        let (base, scale) = match bank {
            Bank::X => (0xf9000000, 8),
            Bank::D => (0xfd000000, 8),
            Bank::Q => (0x3d800000, 16),
        };
        let (n, scaled) = if offset.is_multiple_of(scale) && offset / scale < 4096 {
            (n, offset / scale)
        } else {
            let scratch = if n == 17 || (bank == Bank::X && d == 17) {
                16
            } else {
                17
            };
            // An unscaled address is computed here using just one scratch register.
            self.imm(scratch, offset as u64);
            self.r3(if n == SP { 0x8b206000 } else { ADD }, scratch, n, scratch);
            (scratch, 0)
        };
        self.r2(
            base | (u32::from(load) << 22) | ((scaled as u32) << 10),
            d,
            n,
        );
    }

    pub fn indexed(&mut self, load: bool, bank: Bank, d: Reg, n: Reg, index: Reg) {
        let op = match (bank, load) {
            (Bank::X, true) => 0xf8607800,
            (Bank::X, false) => 0xf8207800,
            (Bank::D, true) => 0xfc607800,
            (Bank::D, false) => 0xfc207800,
            // The vector index is a byte offset, while X and D use a row index.
            (Bank::Q, true) => 0x3ce06800,
            (Bank::Q, false) => 0x3ca06800,
        };
        self.r3(op, d, n, index);
    }

    pub fn byte(&mut self, load: bool, d: Reg, n: Reg, index: Reg) {
        self.r3(if load { 0x38606800 } else { 0x38206800 }, d, n, index);
    }

    pub fn label(&mut self) -> Label {
        let label = Label(self.labels.len());
        self.labels.push(None);
        label
    }

    pub fn bind(&mut self, label: Label) {
        assert!(self.labels[label.0].replace(self.words.len()).is_none());
    }

    pub fn b(&mut self, label: Label) {
        self.branch(0x14000000, label, 26, 0);
    }

    pub fn b_cond(&mut self, cond: Cond, label: Label) {
        self.branch(0x54000000 | cond as u32, label, 19, 5);
    }

    pub fn cbz(&mut self, n: Reg, label: Label) {
        self.branch(0xb4000000 | u32::from(n), label, 19, 5);
    }

    fn branch(&mut self, base: u32, label: Label, bits: u32, shift: u32) {
        self.patches.push((self.words.len(), label, bits, shift));
        self.word(base);
    }

    pub fn finish(mut self) -> Result<Vec<u32>, Error> {
        for (at, label, bits, shift) in self.patches {
            let target =
                self.labels[label.0].ok_or_else(|| Error("unbound branch label".into()))?;
            let distance = target as i64 - at as i64;
            let limit = 1i64 << (bits - 1);
            if !(-limit..limit).contains(&distance) {
                return Err(Error("AArch64 branch is out of range".into()));
            }
            self.words[at] |= ((distance as u32) & ((1 << bits) - 1)) << shift;
        }
        Ok(self.words)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_simd_encodings_match_a64_assembler_words() {
        // Golden words for operands x4/x5/x6, d4/d5/d6, or v4/v5/v6.
        let instructions = [
            (ADD, 0x8b0600a4),
            (SUB, 0xcb0600a4),
            (MUL, 0x9b067ca4),
            (SDIV, 0x9ac60ca4),
            (AND, 0x8a0600a4),
            (OR, 0xaa0600a4),
            (XOR, 0xca0600a4),
            (BIC, 0x8a2600a4),
            (LSLV, 0x9ac620a4),
            (LSRV, 0x9ac624a4),
            (FADD, 0x1e6628a4),
            (FSUB, 0x1e6638a4),
            (FMUL, 0x1e6608a4),
            (FDIV, 0x1e6618a4),
            (VADD, 0x4ee684a4),
            (VSUB, 0x6ee684a4),
            (VFADD, 0x4e66d4a4),
            (VFSUB, 0x4ee6d4a4),
            (VFMUL, 0x6e66dca4),
            (VFDIV, 0x6e66fca4),
            (VFCGT, 0x6ee6e4a4),
            (VFCGE, 0x6e66e4a4),
            (VFCEQ, 0x4e66e4a4),
            (VCGT, 0x4ee634a4),
            (VCGE, 0x4ee63ca4),
            (VCEQ, 0x6ee68ca4),
            (VAND, 0x4e261ca4),
            (VOR, 0x4ea61ca4),
            (VXOR, 0x6e261ca4),
            (VBIC, 0x4e661ca4),
            (VBSL, 0x6e661ca4),
            (0x1f401c00, 0x1f461ca4), // fmadd d4, d5, d6, d7
            (0x4e60cc00, 0x4e66cca4), // fmla v4.2d, v5.2d, v6.2d
        ];
        let mut a = Asm::default();
        for (op, _) in instructions {
            a.r3(op, 4, 5, 6);
        }
        a.select(Bank::X, 4, 5, 6, Cond::Ne);
        a.select(Bank::D, 4, 5, 6, Cond::Ne);
        a.mask(4, Cond::Ge);
        a.copy_from_x(Bank::D, 4, 5);
        a.copy_from_x(Bank::Q, 4, 5);
        a.copy_to_x(Bank::D, 4, 5, 0);
        a.copy_to_x(Bank::Q, 4, 5, 1);
        a.insert_lane(4, 5, 0);
        a.insert_lane(4, 5, 1);
        a.r2(0x7e70d800, 4, 5);
        a.r2(0x4ee0d800, 30, 4);
        a.r2(0x4f410400, 4, 5);
        a.r2(0x6f7f0400, 4, 5);
        a.not(Bank::Q, 4, 5);
        a.not(Bank::X, 4, 5);
        a.lsr(4, 5, 3);
        a.asr(4, 5, 63);
        a.low_bits(4, 5, 3);
        a.cmp(4, 5);
        a.cmp_zero(4);
        let expected = instructions
            .into_iter()
            .map(|(_, word)| word)
            .chain([
                0x9a8610a4, 0x1e661ca4, 0xda9fb3e4, 0x9e6700a4, 0x4e080ca4, 0x9e6600a4, 0x4e183ca4,
                0x4e081ca4, 0x4e181ca4, 0x7e70d8a4, 0x4ee0d89e, 0x4f4104a4, 0x6f7f04a4, 0x6e2058a4,
                0xaa2503e4, 0xd343fca4, 0x937ffca4, 0xd34008a4, 0xeb05009f, 0xf100009f,
            ])
            .collect::<Vec<_>>();
        assert_eq!(a.finish().unwrap(), expected);
    }

    #[test]
    fn memory_immediates_and_signed_branch_displacements() {
        let mut a = Asm::default();
        for bank in [Bank::X, Bank::D, Bank::Q] {
            a.load(bank, 4, 5, 16);
            a.store(bank, 4, 5, 16);
        }
        a.indexed(true, Bank::X, 4, 5, 6);
        a.indexed(true, Bank::D, 4, 5, 6);
        a.indexed(false, Bank::X, 4, 5, 6);
        a.indexed(false, Bank::D, 4, 5, 6);
        a.byte(true, 4, 5, 6);
        a.byte(false, 4, 5, 6);
        a.imm(4, 0x9e3779b97f4a7c15);
        let first = a.label();
        let last = a.label();
        a.bind(first);
        a.b_cond(Cond::Ne, last);
        a.cbz(5, first);
        a.b(first);
        a.bind(last);
        assert_eq!(
            a.finish().unwrap(),
            [
                0xf94008a4, 0xf90008a4, 0xfd4008a4, 0xfd0008a4, 0x3dc004a4, 0x3d8004a4, 0xf86678a4,
                0xfc6678a4, 0xf82678a4, 0xfc2678a4, 0x386668a4, 0x382668a4, 0xd28f82a4, 0xf2afe944,
                0xf2cf3724, 0xf2f3c6e4, 0x54000061, 0xb4ffffe5, 0x17fffffe,
            ]
        );
        let mut invalid = Asm::default();
        let missing = invalid.label();
        invalid.b(missing);
        assert!(invalid.finish().is_err());
    }

    #[test]
    fn fast_path_encodings_match_a64_assembler_words() {
        let mut a = Asm::default();
        let target = a.label();
        a.fcmp(5, 6);
        a.b_cond(Cond::Vc, target);
        a.r2(VCGE_ZERO, 4, 5);
        a.bind(target);
        a.dup_d(4, 5, 1);
        a.indexed(true, Bank::Q, 4, 5, 6);
        a.indexed(false, Bank::Q, 4, 5, 6);
        a.select_invert(4, 5, 6, Cond::Vc);
        a.lsl(4, 5, 3);
        assert_eq!(
            a.finish().unwrap(),
            [
                0x1e6620a0, 0x54000047, 0x6ee088a4, 0x5e1804a4, 0x3ce668a4, 0x3ca668a4, 0xda8670a4,
                0xd37df0a4,
            ]
        );
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod native_tests {
    use super::*;
    use crate::mem::Executable;

    const RET: u32 = 0xd65f03c0;

    #[test]
    fn fcmp_and_b_vc_test_ordered_flags_on_hardware() {
        let mut a = Asm::default();
        let ordered = a.label();
        a.fcmp(0, 1);
        a.b_cond(Cond::Vc, ordered);
        a.imm(0, 2);
        a.word(RET);
        a.bind(ordered);
        a.mask(0, Cond::Eq);
        a.word(RET);
        let code = Executable::new(&a.finish().unwrap()).unwrap();
        let cmp: unsafe extern "C" fn(f64, f64) -> u64 =
            unsafe { std::mem::transmute(code.entry()) };
        for (x, y, mask) in [
            (-0.0, 0.0, u64::MAX),
            (1.0, 2.0, 0),
            (f64::NAN, 3.0, 2),
            (-f64::NAN, 3.0, 2),
            (3.0, -f64::NAN, 2),
        ] {
            assert_eq!(unsafe { cmp(x, y) }, mask);
        }
    }

    #[test]
    fn neon_fp_comparisons_and_vsub_execute_with_exact_lane_masks() {
        let mut a = Asm::default();
        a.load(Bank::Q, 0, 0, 0);
        a.load(Bank::Q, 1, 1, 0);
        a.r3(VXOR, 3, 3, 3);
        for (i, op) in [VFCEQ, VFCGT, VFCGE].into_iter().enumerate() {
            a.r3(op, 2, 0, 1);
            a.store(Bank::Q, 2, 2, i * 32);
            a.r3(VSUB, 2, 3, 2);
            a.store(Bank::Q, 2, 2, i * 32 + 16);
        }
        a.word(RET);
        let code = Executable::new(&a.finish().unwrap()).unwrap();
        let compare: unsafe extern "C" fn(*const f64, *const f64, *mut [[u64; 2]; 6]) =
            unsafe { std::mem::transmute(code.entry()) };
        for (lhs, rhs, expected) in [
            ([-0.0, 2.0], [0.0, 1.0], [[1, 0], [0, 1], [1, 1]]),
            ([f64::NAN, -f64::NAN], [1.0, -1.0], [[0, 0]; 3]),
            ([1.0, -1.0], [-f64::NAN, f64::NAN], [[0, 0]; 3]),
        ] {
            let mut result = [[42; 2]; 6];
            unsafe { compare(lhs.as_ptr(), rhs.as_ptr(), &mut result) };
            for (i, lanes) in expected.into_iter().enumerate() {
                assert_eq!(result[i * 2], lanes.map(|x| 0u64.wrapping_sub(x)));
                assert_eq!(result[i * 2 + 1], lanes);
            }
        }
    }

    #[test]
    fn indexed_q_load_store_and_scalar_dup_preserve_lane_bits() {
        let mut a = Asm::default();
        a.lsl(2, 2, 3);
        a.lsl(3, 3, 3);
        a.indexed(true, Bank::Q, 5, 0, 2);
        a.indexed(false, Bank::Q, 5, 1, 3);
        a.dup_d(4, 5, 1);
        a.store(Bank::D, 4, 1, 0);
        a.word(RET);
        let code = Executable::new(&a.finish().unwrap()).unwrap();
        let copy: unsafe extern "C" fn(*const u64, *mut u64, usize, usize) =
            unsafe { std::mem::transmute(code.entry()) };
        for nan in [f64::NAN, -f64::NAN] {
            let values = [7, (-0.0f64).to_bits(), nan.to_bits(), 9];
            let mut out = [42; 6];
            unsafe { copy(values.as_ptr(), out.as_mut_ptr(), 1, 3) };
            assert_eq!(out, [values[2], 42, 42, values[1], values[2], 42]);
        }
    }
}
