//! Lock-free community memory quota controller for safe P2P inference.

use std::sync::atomic::{AtomicU64, Ordering};

/// Guarantees that donated community memory never exceeds `limit_bytes`.
pub struct CommunityQuota {
    limit_bytes: u64,
    used_bytes: AtomicU64,
}

pub struct QuotaLease<'a> {
    quota: &'a CommunityQuota,
    bytes: u64,
}

impl CommunityQuota {
    pub const fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes,
            used_bytes: AtomicU64::new(0),
        }
    }

    pub fn try_acquire(&self, bytes: u64) -> Option<QuotaLease<'_>> {
        if bytes == 0 {
            return None;
        }
        let mut cur = self.used_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > self.limit_bytes {
                return None;
            }
            match self.used_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(QuotaLease { quota: self, bytes }),
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn used(&self) -> u64 {
        self.used_bytes.load(Ordering::Acquire)
    }

    pub fn limit(&self) -> u64 {
        self.limit_bytes
    }

    pub fn available(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.used())
    }
}

impl Drop for QuotaLease<'_> {
    fn drop(&mut self) {
        self.quota
            .used_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}
