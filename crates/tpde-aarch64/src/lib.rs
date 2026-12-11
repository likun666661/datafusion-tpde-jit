//! Typed row-kernel SSA and a direct AArch64 emitter.
mod analysis;
mod codegen;
mod enc;
pub mod ir;
mod mem;
mod regalloc;

pub use codegen::{
    AggregateTable, CodegenMode, CompileStats, CompiledExprKernel, CompiledFilterProjectKernel,
    CompiledFusedFilterAggKernel, CompiledKernel, Input, InputValues, KernelOutput,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// Shared buffer ABI for the independent benchmark compiler.
#[doc(hidden)]
pub mod abi {
    pub use crate::codegen::{
        Args, DIRECT_SIZE, HASH_MULTIPLIER, RESIZE_FLAG, RawInput, RawOutput,
    };
}
