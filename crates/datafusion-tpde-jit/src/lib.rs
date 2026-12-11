//! DataFusion physical expression lowering and native fused execution plans.
pub mod exec;
pub mod lower;
pub mod rule;
pub mod session;

pub use rule::{JitConfig, JitFusionRule};
pub use session::{jit_session, jit_session_with_rule};
pub use tpde_aarch64::CodegenMode;
