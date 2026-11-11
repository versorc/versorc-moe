// ============================================================================
// EXTENSIVE AUDIT: ERROR DOMAIN IN TOPOLOGICAL SOFTMAX (Base-2 Shift)
// Evaluation over 8-element vectors (Real TurboQuant structure)
// ============================================================================

use std::time::Instant;

// Traditional Floating-Point Softmax (Base e)
fn traditional_softmax(input: &[f32; 8], output: &mut [f32; 8]) {
    let mut max_val = input[0];
    for &x in input.iter() {
        if x > max_val { max_val = x; }
    }
    
    let mut sum = 0.0_f32;
    for i in 0..8 {
        output[i] = (input[i] - max_val).exp();
        sum += output[i];
    }
    
    let inv_sum = 1.0 / sum;
    for i in 0..8 {
        output[i] *= inv_sum;
    }
}

// Topological Softmax (Bit-Shift, Base-2 Integer on 3-bits)
fn topological_shift_softmax(input_3bit: &[u32; 8], output: &mut [f32; 8]) {
    let mut sum = 0;
    let mut shifted_vals = [0u32; 8];
    for i in 0..8 {
        let val = 1 << input_3bit[i];
        shifted_vals[i] = val;
        sum += val;
    }
    let fsum = sum as f32;
    for i in 0..8 { output[i] = shifted_vals[i] as f32 / fsum; }
}

// Enhanced Topological Softmax (Geometric + Logic Fraction)
// Uses identity e^x = 2^(1.44 * x). Approximates fraction using
// (1 + fraction) << integer bits.
fn enhanced_topological_softmax(input_3bit: &[u32; 8], output: &mut [f32; 8]) {
    let mut sum = 0;
    let mut vals = [0u32; 8];
    
    for i in 0..8 {
        // Fast topological multiplication (x * 1.442) approximated via shifts
        // 1.44 * 16 ≈ 23
        let scaled = input_3bit[i] * 23; 
        
        let int_part = scaled >> 4;   // Division by 16 (Shift)
        let frac_part = scaled & 15;  // Modulo 16 (AND mask)
        
        // Approximation: 2^(int + frac) ≈ (16 + frac) << int_part
        let val = (16 + frac_part) << int_part;
        
        vals[i] = val;
        sum += val;
    }
    
    let fsum = sum as f32;
    for i in 0..8 { output[i] = vals[i] as f32 / fsum; }
}

// Fast Pseudo-Random Generator (Xorshift)
struct Rng { state: u32 }
impl Rng {
    fn new(seed: u32) -> Self { Self { state: seed } }
    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 17;
        self.state ^= self.state << 5;
        (self.state % 1000) as f32 / 100.0 // Range 0.0 to 10.0
    }
}

fn main() {
    println!("============================================================");
    println!(" DOMAIN AUDIT: ENHANCED TOPOLOGICAL SOFTMAX (FRACTIONAL)");
    println!("============================================================\n");

    const TEST_ITERATIONS: usize = 1_000_000;
    let mut rng = Rng::new(42); 
    
    let mut top1_match_shift = 0;
    let mut top1_match_enhanced = 0;
    
    let mut max_div_shift = 0.0_f32;
    let mut max_div_enhanced = 0.0_f32;
    
    let start = Instant::now();
    
    for _ in 0..TEST_ITERATIONS {
        let mut raw_tensor = [0.0_f32; 8];
        for i in 0..8 { raw_tensor[i] = rng.next_f32(); }
        
        let mut min = raw_tensor[0];
        let mut max = raw_tensor[0];
        for &x in raw_tensor.iter() {
            if x < min { min = x; }
            if x > max { max = x; }
        }
        let range = max - min;
        let scale = if range == 0.0 { 1.0 } else { range / 7.0 };
        let inv_scale = 1.0 / scale;
        
        let mut q_tensor = [0u32; 8];
        for i in 0..8 {
            q_tensor[i] = ((raw_tensor[i] - min) * inv_scale).round().clamp(0.0, 7.0) as u32;
        }

        let mut out_trad = [0.0_f32; 8];
        traditional_softmax(&raw_tensor, &mut out_trad);
        
        let mut out_shift = [0.0_f32; 8];
        topological_shift_softmax(&q_tensor, &mut out_shift);
        
        let mut out_enhanced = [0.0_f32; 8];
        enhanced_topological_softmax(&q_tensor, &mut out_enhanced);
        
        let mut max_trad = 0;
        let mut max_shift = 0;
        let mut max_enhanced = 0;
        
        for i in 1..8 {
            if out_trad[i] > out_trad[max_trad] { max_trad = i; }
            if out_shift[i] > out_shift[max_shift] { max_shift = i; }
            if out_enhanced[i] > out_enhanced[max_enhanced] { max_enhanced = i; }
        }
        
        if max_trad == max_shift { top1_match_shift += 1; }
        if max_trad == max_enhanced { top1_match_enhanced += 1; }
        
        for i in 0..8 {
            let d_shift = (out_trad[i] - out_shift[i]).abs();
            if d_shift > max_div_shift { max_div_shift = d_shift; }
            
            let d_enh = (out_trad[i] - out_enhanced[i]).abs();
            if d_enh > max_div_enhanced { max_div_enhanced = d_enh; }
        }
    }
    
    let elapsed = start.elapsed();
    
    println!("[INFO] 1 Million Blocks Audited in {:?}", elapsed);
    println!("------------------------------------------------------------");
    println!(">>> (V1) BASIC SHIFT INVARIANCE:    {:.2}% | Max Divergence: {:.4}", 
             100.0 * top1_match_shift as f64 / TEST_ITERATIONS as f64, max_div_shift);
    println!(">>> (V2) ENHANCED LOGIC INVARIANCE: {:.2}% | Max Divergence: {:.4}", 
             100.0 * top1_match_enhanced as f64 / TEST_ITERATIONS as f64, max_div_enhanced);
    println!("------------------------------------------------------------");
}
