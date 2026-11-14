use versorc_sys::exponential_diastole::{DiastoleV2Governor, ThermalLevel};
use sysinfo::Components;
use std::thread::sleep;
use std::time::Duration;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use chrono::Local;

fn main() {
    println!("==========================================================================");
    println!(" VERSORC SYSTEMS: DIASTOLE v2 DAEMON (RUST EDITION)");
    println!("   Controller: Cgroups v2 + AMD P-State EPP + Boost Gate");
    println!("==========================================================================\n");

    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    
    ctrlc::set_handler(move || {
        r.store(false, Ordering::SeqCst);
    }).expect("Error setting Ctrl-C handler");

    let mut governor = DiastoleV2Governor::new();
    let mut components = Components::new();

    // Capture original state
    governor.capture_rollback_state();
    println!("[INIT] Original state captured: governor={}, epp={}, boost={}",
             governor.rollback.original_governor,
             governor.rollback.original_epp,
             governor.rollback.original_boost);

    while running.load(Ordering::SeqCst) {
        components.refresh();
        let mut cpu_temp = 45.0;
        
        for c in components.list() {
            let label = c.label().to_lowercase();
            if label.contains("tctl") || label.contains("temp1") || label.contains("k10temp") {
                cpu_temp = c.temperature() as f64;
                break;
            }
        }

        let target_level = governor.calculate_thermal_level(cpu_temp);
        if target_level != governor.current_level {
            let time = Local::now().format("%H:%M:%S");
            println!("[{}] Thermal change: {:.1}C | {:?} -> {:?}", time, cpu_temp, governor.current_level, target_level);
            governor.apply_thermal_level(target_level);
        }

        // Adaptive Backoff
        match governor.current_level {
            ThermalLevel::Idle      => sleep(Duration::from_secs(10)),
            ThermalLevel::Warm      => sleep(Duration::from_secs(5)),
            ThermalLevel::Hot       => sleep(Duration::from_secs(3)),
            ThermalLevel::Critical  => sleep(Duration::from_secs(1)),
            ThermalLevel::Emergency => sleep(Duration::from_millis(500)),
        }
    }

    println!("\n[SHUTDOWN] Restoring original system state...");
    governor.restore_original_state();
    println!("[SHUTDOWN] Daemon safely stopped.");
}
