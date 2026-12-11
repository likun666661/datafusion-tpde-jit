use crate::{JitConfig, JitFusionRule};
use datafusion::execution::SessionStateBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use std::sync::Arc;

pub fn jit_session(session: SessionConfig, jit: JitConfig) -> SessionContext {
    jit_session_with_rule(session, jit).0
}

pub fn jit_session_with_rule(
    session: SessionConfig,
    jit: JitConfig,
) -> (SessionContext, Arc<JitFusionRule>) {
    let rule = Arc::new(JitFusionRule::new(jit));
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(session)
        .with_physical_optimizer_rule(Arc::clone(&rule) as _)
        .build();
    (SessionContext::new_with_state(state), rule)
}
