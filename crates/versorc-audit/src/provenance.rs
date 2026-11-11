// ============================================================================
// VERSORC-AUDIT: DATA PROVENANCE
// License: Apache-2.0
//
// Every audit report must declare where its numbers came from. A report is only
// eligible to print PASS when its data source is `Measured`; synthetic
// experiments and shape-incompatible runs can never satisfy a boundary.
// ============================================================================

/// Where the numbers in an audit report came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataSource {
    /// Values were read from a real model container and/or measured on this host.
    Measured,
    /// Values come from deterministic synthetic inputs or an analytical model.
    /// Useful as an experiment, never as evidence about the engine.
    Synthetic,
    /// The experiment cannot run against the loaded model (e.g. the container is
    /// 100% hot, so there is no cold-cluster domain to audit).
    NotApplicable,
}

impl DataSource {
    pub fn label(self) -> &'static str {
        match self {
            DataSource::Measured => "MEASURED (model bytes + silicon counters)",
            DataSource::Synthetic => "SYNTHETIC (not model data)",
            DataSource::NotApplicable => "NOT_APPLICABLE (model shape has no domain)",
        }
    }

    /// Only measured data can satisfy an audit boundary.
    pub fn is_pass_eligible(self) -> bool {
        matches!(self, DataSource::Measured)
    }
}

/// Renders the status word for a report, refusing to print PASS for anything
/// that was not measured.
pub fn status_word(passed: bool, source: DataSource) -> &'static str {
    if !source.is_pass_eligible() {
        "N/A"
    } else if passed {
        "PASS"
    } else {
        "FAIL"
    }
}
