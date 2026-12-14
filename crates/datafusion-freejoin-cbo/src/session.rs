use crate::{CboConfig, FreeJoinCboRule};
use datafusion::{
    execution::SessionStateBuilder,
    physical_optimizer::PhysicalOptimizerRule,
    prelude::{SessionConfig, SessionContext},
};
use std::sync::Arc;

/// Pass Some(Arc::new(JitFusionRule::new(...))) to fuse eligible scan
/// pipelines after join selection, without linking a JIT into this crate.
pub fn freejoin_session(
    session: SessionConfig,
    config: CboConfig,
    jit: Option<Arc<dyn PhysicalOptimizerRule + Send + Sync>>,
) -> SessionContext {
    let mut builder = SessionStateBuilder::new_with_default_features()
        .with_config(session)
        .with_physical_optimizer_rule(Arc::new(FreeJoinCboRule::new(config)));
    if let Some(rule) = jit {
        builder = builder.with_physical_optimizer_rule(rule);
    }
    SessionContext::new_with_state(builder.build())
}
