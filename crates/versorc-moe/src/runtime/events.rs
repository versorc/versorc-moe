// ============================================================================
// VERSORC-RUNTIME: STRUCTURED ENGINE OBSERVABILITY EVENTS
// License: Apache-2.0
// ============================================================================

//! Typed engine events decoupled from terminal ANSI formatting so CLI, TUI,
//! HTTP server, Python bindings, and `versorc-audit` consume identical facts.

/// Structured event emitted at engine boundaries (device selection, pipeline
/// compilation, explicit fallbacks, artifact integrity, and KV compaction).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineEvent {
    DeviceSelected {
        name: String,
        vendor_id: u32,
        default_subgroup: u32,
        min_subgroup: u32,
        max_subgroup: u32,
        size_control: bool,
        full_subgroups: bool,
        dp4a: bool,
    },
    PipelineCompiled {
        name: String,
        subgroup_size: u32,
        full_subgroups: bool,
        cache_hit: bool,
    },
    BackendFallback {
        component: String,
        from: String,
        to: String,
        reason: String,
    },
    IntegrityVerified {
        path: String,
        method: String,
        bytes: u64,
    },
    IntegrityFailed {
        context: String,
        expected: String,
        actual: String,
    },
    KvCompacted {
        dropped_tokens: usize,
        retained_tokens: usize,
    },
}

/// Optional observer sink for structured engine events.
pub type EngineEventSink = std::sync::Arc<dyn Fn(EngineEvent) + Send + Sync>;
