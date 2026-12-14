//! Physical join optimization and aggregate-at-source multiway joins for DataFusion.
pub mod colt;
pub mod dpccp;
pub mod freejoin;
pub mod hypergraph;
pub mod rule;
pub mod session;
pub mod sip;
pub mod stats;

type Plan = std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>;
pub use rule::{CboConfig, FreeJoinCboRule};
pub use session::freejoin_session;
