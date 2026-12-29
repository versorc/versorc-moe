// ============================================================================
// VERSORC-RUNTIME: LOGITS SAMPLER & SAMPLING STRATEGIES
// License: Apache-2.0
//
// Fast Numerically Stable Greedy, Temperature, Top-P, DRY Loop-Breaker & FastRng
// ============================================================================

/// Parameters governing autoregressive token sampling.
#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub dry_multiplier: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
        }
    }
}

impl SamplingParams {
    pub fn new(temperature: f32, top_p: f32, repetition_penalty: f32) -> Self {
        Self {
            temperature,
            top_p,
            repetition_penalty,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
        }
    }
}

/// High-speed 64-bit pseudo-random number generator (SplitMix64).
/// Completely deterministic, zero dependencies, no mutex or heap allocation.
#[derive(Debug, Clone, Copy)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 { 0x853c49e6748fea9b } else { seed };
        Self { state }
    }

    pub fn from_entropy(salt: u64) -> Self {
        let nanos = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            Ok(d) => d.as_nanos() as u64,
            Err(_) => 0x9e3779b97f4a7c15,
        };
        Self::new(nanos ^ salt.wrapping_mul(0x517cc1b727220a95))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        let val = self.next_u64();
        ((val >> 40) as f32) / (1u32 << 24) as f32
    }
}

/// Numerically stable greedy sampling (argmax).
pub fn sample_greedy(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;

    for (id, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_id = id as u32;
        }
    }

    best_id
}

/// Standard repetition penalty backward-compatibility wrapper.
pub fn apply_repetition_penalty(logits: &mut [f32], recent_tokens: &[u32], penalty: f32) {
    apply_advanced_penalties(logits, recent_tokens, penalty, 0.0, 0.0);
}

/// Applies explicit repetition, frequency, and presence penalties to logits in-place.
///
/// 1. Base Repetition Penalty (CTRL / llama.cpp):
///    Each distinct token in the last 128 generated positions is scaled by `repetition_penalty` once
///    when `repetition_penalty > 1.0`.
/// 2. Frequency & Presence Penalty (OpenAI API / vLLM):
///    Applied strictly when explicitly requested (`> 0.0`); zero hidden drift is added otherwise.
pub fn apply_advanced_penalties(
    logits: &mut [f32],
    recent_tokens: &[u32],
    repetition_penalty: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
) {
    if recent_tokens.is_empty() {
        return;
    }
    let window_slice = if recent_tokens.len() > 128 {
        &recent_tokens[recent_tokens.len() - 128..]
    } else {
        recent_tokens
    };

    let mut counts: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for &tok in window_slice {
        *counts.entry(tok).or_insert(0) += 1;
    }

    let has_rep = repetition_penalty > 1.0001;
    let has_freq = frequency_penalty > 0.0001;
    let has_pres = presence_penalty > 0.0001;
    if !has_rep && !has_freq && !has_pres {
        return;
    }

    for (&tok, &count) in &counts {
        let idx = tok as usize;
        if idx >= logits.len() {
            continue;
        }

        // 1. Base CTRL / llama.cpp repetition divisor (once per distinct token)
        if has_rep {
            if logits[idx] > 0.0 {
                logits[idx] /= repetition_penalty;
            } else {
                logits[idx] *= repetition_penalty;
            }
        }

        // 2. Explicit frequency penalty only
        if has_freq {
            logits[idx] -= frequency_penalty * (count as f32);
        }

        // 3. Explicit presence penalty only
        if has_pres {
            logits[idx] -= presence_penalty;
        }
    }
}

/// DRY (Don't Repeat Yourself) sequence loop breaker.
/// Detects when the current suffix of generated tokens matches a previous phrase of length
/// `min_len >= 6`, and progressively penalizes the token that would verbatim continue the loop.
///
/// Unlike crude 4-gram bans (which destroy morphology like "de la " in Spanish), DRY only activates
/// on long syntactic phrases (>= 6 tokens), specifically eradicating numbered list repetition loops
/// (e.g., "7. Implement additional functions... 8. Implement additional functions...").
pub fn apply_dry_sequence_penalty(
    logits: &mut [f32],
    recent_tokens: &[u32],
    min_len: usize,
    base_penalty: f32,
) {
    let min_k = min_len.max(6);
    let total_len = recent_tokens.len();
    if total_len < min_k * 2 {
        return;
    }

    let search_window = if total_len > 256 {
        &recent_tokens[total_len - 256..]
    } else {
        recent_tokens
    };
    let w_len = search_window.len();

    let max_k = (w_len / 2).min(16);
    let mut longest_match = 0usize;
    let mut forbidden_token: Option<usize> = None;

    for k in (min_k..=max_k).rev() {
        let suffix = &search_window[w_len - k..];
        let preceding = &search_window[..w_len - k];
        if preceding.len() < k {
            continue;
        }

        for i in 0..=preceding.len() - k {
            if &preceding[i..i + k] == suffix && i + k < preceding.len() {
                let next_tok = preceding[i + k] as usize;
                if next_tok < logits.len() {
                    longest_match = k;
                    forbidden_token = Some(next_tok);
                    break;
                }
            }
        }
        if forbidden_token.is_some() {
            break;
        }
    }

    if let Some(tok_idx) = forbidden_token {
        let damp = base_penalty * ((longest_match - min_k + 1) as f32).powf(1.2);
        logits[tok_idx] -= damp;
    }
}

/// Disallows tokens that would complete an N-gram that has already appeared in `recent_tokens`.
pub fn block_ngram_repetitions(logits: &mut [f32], recent_tokens: &[u32], n: usize) {
    if n == 0 || recent_tokens.len() < n {
        return;
    }
    let prefix = &recent_tokens[recent_tokens.len() - (n - 1)..];
    let search_slice = &recent_tokens[..recent_tokens.len() - 1];
    if search_slice.len() >= n {
        for window in search_slice.windows(n) {
            if &window[..n - 1] == prefix {
                let forbidden_tok = window[n - 1] as usize;
                if forbidden_tok < logits.len() {
                    logits[forbidden_tok] = -1e9;
                }
            }
        }
    }
}

/// Samples a token given logits, generated-token history, and sampling parameters.
///
/// Pure greedy decoding (`temperature <= 0.001 || top_p <= 0.001`) preserves exact model
/// argmax without implicit DRY or hidden frequency drift. DRY runs only when explicitly
/// enabled (`dry_multiplier > 0.0`) during non-greedy sampling.
pub fn sample_token(
    logits: &mut [f32],
    recent_tokens: &[u32],
    params: &SamplingParams,
    rng_unit: f32,
) -> u32 {
    if params.temperature <= 0.001 || params.top_p <= 0.001 {
        return sample_greedy(logits);
    }

    apply_advanced_penalties(
        logits,
        recent_tokens,
        params.repetition_penalty,
        params.frequency_penalty,
        params.presence_penalty,
    );
    if params.dry_multiplier > 0.0001 {
        apply_dry_sequence_penalty(logits, recent_tokens, 6, params.dry_multiplier);
    }

    sample_top_p(logits, params.temperature, params.top_p, rng_unit)
}

/// Samples a token while enforcing an optional grammar constraint.
/// If `constraint` is `Some`, applies logit masking before sampling and commits the sampled token.
/// Returns `(sampled_token, should_stop)`.
pub fn sample_token_constrained(
    logits: &mut [f32],
    recent_tokens: &[u32],
    params: &SamplingParams,
    rng_unit: f32,
    constraint: Option<&mut crate::runtime::grammar::GrammarConstraint>,
) -> (u32, bool) {
    if let Some(c) = constraint {
        match c.apply_mask(logits) {
            Ok(stop) if stop => return (0, true),
            Err(_) => return (0, true),
            _ => {}
        }
        let tok = sample_token(logits, recent_tokens, params, rng_unit);
        let stop = c.commit_token(tok).unwrap_or(true);
        (tok, stop)
    } else {
        (sample_token(logits, recent_tokens, params, rng_unit), false)
    }
}

/// Temperature and Top-P (Nucleus) sampling with stable softmax.
pub fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_unit: f32) -> u32 {
    if temperature <= 0.001 || top_p <= 0.001 {
        return sample_greedy(logits);
    }

    // 1. Temperature scaling
    let inv_temp = 1.0 / temperature;
    let mut max_val = f32::NEG_INFINITY;
    let mut max_id = 0u32;
    for (idx, &v) in logits.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_id = idx as u32;
        }
    }
    if !max_val.is_finite() {
        return 0;
    }

    // Fast filter: skip calling libm `expf()` on the ~99.9% of vocabulary entries more than
    // 20 nats below `max_val` (`exp(-20) = 2.06e-9`; total dropped tail across 50k vocab < 1e-4).
    // This avoids ~49,000 scalar `expf()` / subnormal underflow stalls per token at low temperature.
    let logit_cutoff = max_val - 20.0 * temperature;
    let mut sum_prob = 0.0f32;
    let mut candidates: Vec<(u32, f32)> = Vec::with_capacity(256);

    for (idx, &v) in logits.iter().enumerate() {
        if v >= logit_cutoff {
            let p = ((v - max_val) * inv_temp).exp();
            sum_prob += p;
            candidates.push((idx as u32, p));
        }
    }

    if sum_prob <= 0.0 || !sum_prob.is_finite() || candidates.is_empty() {
        return max_id;
    }

    candidates.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // 2. Top-P cutoff
    let mut cumulative = 0.0f32;
    let mut cutoff_idx = candidates.len();

    for (i, (_, p)) in candidates.iter().enumerate() {
        cumulative += p / sum_prob;
        if cumulative >= top_p {
            cutoff_idx = i + 1;
            break;
        }
    }

    let top_candidates = &candidates[..cutoff_idx];
    let top_sum: f32 = top_candidates.iter().map(|(_, p)| p).sum();

    // 3. Sample from candidates using rng_unit in [0, 1)
    let threshold = rng_unit.clamp(0.0, 0.999999) * top_sum;
    let mut acc = 0.0f32;

    for &(id, p) in top_candidates {
        acc += p;
        if acc >= threshold {
            return id;
        }
    }

    top_candidates[0].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sample_greedy_argmax() {
        let logits = vec![-1.0, 5.0, 2.0, 0.5];
        assert_eq!(sample_greedy(&logits), 1);
    }

    #[test]
    fn test_sample_top_p_deterministic_cutoff() {
        let logits = vec![10.0, 0.0, -10.0];
        let chosen = sample_top_p(&logits, 0.1, 0.5, 0.0);
        assert_eq!(chosen, 0);
    }

    #[test]
    fn test_explicit_repetition_and_frequency_penalty_no_hidden_drift() {
        let mut logits = vec![10.0, 5.0, 1.0];
        let history = vec![0, 1, 0, 0];
        // Without explicit frequency_penalty, count >= 3 must NOT add hidden -0.15 drift.
        apply_repetition_penalty(&mut logits, &history, 1.2);
        assert!((logits[0] - (10.0 / 1.2)).abs() < 1e-4);
        assert!((logits[1] - (5.0 / 1.2)).abs() < 1e-4);
        assert_eq!(logits[2], 1.0);

        let mut logits_freq = vec![10.0, 5.0, 1.0];
        apply_advanced_penalties(&mut logits_freq, &history, 1.0, 0.25, 0.0);
        assert!((logits_freq[0] - (10.0 - 0.75)).abs() < 1e-4);
        assert!((logits_freq[1] - (5.0 - 0.25)).abs() < 1e-4);
        assert_eq!(logits_freq[2], 1.0);
    }

    #[test]
    fn test_greedy_sample_token_skips_implicit_penalties_and_dry() {
        let history = vec![10, 11, 12, 13, 14, 15, 0, 2, 10, 11, 12, 13, 14, 15];
        let mut logits = vec![0.0f32; 20];
        logits[0] = 5.0; // Argmax that DRY would have suppressed if active
        logits[1] = 4.9;
        let params = SamplingParams {
            temperature: 0.0,
            top_p: 0.9,
            repetition_penalty: 1.5,
            frequency_penalty: 1.0,
            presence_penalty: 1.0,
            dry_multiplier: 4.0,
        };
        assert_eq!(sample_token(&mut logits, &history, &params, 0.5), 0);
        assert_eq!(logits[0], 5.0);
    }

    #[test]
    fn test_dry_loop_breaker_suppresses_continuation() {
        // Repeated clause: tokens [10, 11, 12, 13, 14, 15] followed by 99
        // History: [10, 11, 12, 13, 14, 15, 99, 100, 10, 11, 12, 13, 14, 15]
        let history = vec![10, 11, 12, 13, 14, 15, 99, 100, 10, 11, 12, 13, 14, 15];
        let mut logits = vec![5.0f32; 105];

        apply_dry_sequence_penalty(&mut logits, &history, 6, 4.0);

        // Token 99 must be damped, while other tokens remain at 5.0
        assert!(
            logits[99] < 1.1,
            "Token 99 should be suppressed by DRY, got {}",
            logits[99]
        );
        assert_eq!(logits[98], 5.0);
        assert_eq!(logits[100], 5.0);
    }

    #[test]
    fn test_dry_does_not_affect_short_phrases() {
        // Short repetition: [1, 2, 3] repeated
        let history = vec![1, 2, 3, 9, 1, 2, 3];
        let mut logits = vec![5.0f32; 20];

        apply_dry_sequence_penalty(&mut logits, &history, 6, 4.0);

        // Token 9 must NOT be suppressed because length 3 is < min_len 6
        assert_eq!(logits[9], 5.0);
    }

    #[test]
    fn test_fast_rng_distribution() {
        let mut rng = FastRng::new(12345);
        for _ in 0..100 {
            let f = rng.next_f32();
            assert!((0.0..1.0).contains(&f), "Float {} must be in [0.0, 1.0)", f);
        }
    }
}
