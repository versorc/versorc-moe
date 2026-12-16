//! Hardware thermal governor, fan curve orchestrator, permissive process passthrough,
//! and dynamic core rotator for `versorc`.

pub mod hardware_fan_curve;
pub mod permissive_whitelist;
pub mod thermal_core_rotator;
pub mod thermal_governor;

pub use thermal_governor::{
    AtomicThermalState, BackgroundThermalMonitor, ExecutionTarget, ThermalHardwareGovernor,
};
