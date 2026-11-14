// ============================================================================
// VERSORC-AI CLI: INTERACTIVE IN-TERMINAL REPL CHAT (Zero HTTP / Zero Sockets)
// License: Apache-2.0
// ============================================================================

use std::io::{self, BufRead, Write};
use std::time::Instant;
use versorc_runtime::sampler::SamplingParams;

/// Reads one line from `reader`.
///
/// Returns `None` on EOF (`Ok(0)`) or on an I/O error, which is the signal the
/// REPL uses to terminate. Without this, `read_line` returning `Ok(0)` looks
/// like an empty line and the loop spins forever on a closed stdin.
fn read_line_or_eof<R: BufRead>(reader: &mut R) -> Option<String> {
    let mut buf = String::new();
    match reader.read_line(&mut buf) {
        Ok(0) => None,
        Ok(_) => Some(buf),
        Err(_) => None,
    }
}

pub fn handle_chat(args: &[String]) {
    crate::print_banner();

    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let gguf_path = args
        .iter()
        .position(|a| a == "--gguf" || a == "-g")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let cluster_spec = args
        .iter()
        .position(|a| a == "--shard-map" || a == "--peers" || a == "--cluster" || a == "--shard")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str());

    let (backend, tokenizer, model_filename) = match crate::serve::load_configured_backend(
        model_path,
        gguf_path,
        cluster_spec,
    ) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("\x1b[31m[ERROR] {}\x1b[0m", e);
            eprintln!("Usage: versorc-moe chat [--model <tag-or-path>] [--gguf <base.gguf>] [--shard-map <path|spec>] [--peers <host:port,...>]");
            eprintln!("Tip: Run 'versorc-moe models' to see all available models in local and system stores.");
            std::process::exit(1);
        }
    };

    println!("\n\x1b[32m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[32m║  VERSORC-MOE INTERACTIVE TERMINAL CHAT READY                                 ║\x1b[0m");
    println!("\x1b[32m║  Active Model: {:<61} ║\x1b[0m", model_filename);
    println!(
        "\x1b[32m║  Engine:       {:<61} ║\x1b[0m",
        if backend.is_moe() {
            "Multi-Strata MoE (VRAM / DRAM / ZRAM LZ4 / NVMe Cold)"
        } else {
            "Dense INT4 VRC Engine"
        }
    );
    println!("\x1b[32m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
    println!("\x1b[90mCommands: '/exit' or 'exit' to quit | '/reset' to clear context\x1b[0m\n");

    let is_olmoe = model_filename.to_lowercase().contains("olmoe");
    let params = if is_olmoe {
        SamplingParams::new(0.2, 0.9, 1.1)
    } else {
        SamplingParams::new(0.0, 0.9, 1.1)
    };

    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();

    loop {
        print!("\x1b[1;36muser>\x1b[0m ");
        let _ = io::stdout().flush();

        let user_input = match read_line_or_eof(&mut stdin_lock) {
            Some(line) => line,
            None => {
                // EOF or read error: terminate instead of spinning on closed stdin.
                println!("\x1b[33mExiting VersorC Chat (stdin closed). Goodbye!\x1b[0m");
                break;
            }
        };

        let trimmed = user_input.trim();
        if trimmed.is_empty() {
            continue;
        }

        if trimmed == "/exit" || trimmed == "exit" || trimmed == "/quit" || trimmed == "quit" {
            println!("\x1b[33mExiting VersorC Chat. Goodbye!\x1b[0m");
            break;
        }

        if trimmed == "/reset" || trimmed == "reset" {
            backend.reset_cache();
            println!("\x1b[33m[Context Cleared]\x1b[0m\n");
            continue;
        }

        // Format prompt according to model distribution (base vs instruct/chat/coder)
        let lower_name = model_filename.to_lowercase();
        let is_base = lower_name.contains("-base");
        let is_granite = lower_name.contains("granite");
        let prompt_str = if is_base {
            if trimmed.starts_with("def ")
                || trimmed.starts_with("class ")
                || trimmed.starts_with("import ")
                || trimmed.contains('{')
            {
                format!("{}\n", trimmed)
            } else if trimmed.ends_with(':')
                || trimmed.ends_with(" is")
                || trimmed.ends_with(" are")
            {
                format!("{} ", trimmed)
            } else {
                format!("User: {}\nAssistant: ", trimmed)
            }
        } else if is_granite {
            format!(
                "<|start_of_role|>system<|end_of_role|>You are Granite, developed by IBM. You are a helpful AI programming assistant.<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>{}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>",
                trimmed
            )
        } else {
            format!(
                "<|im_start|>system\nYou are a helpful programming assistant.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                trimmed
            )
        };
        let mut prompt_tokens = tokenizer.encode(&prompt_str);
        if let Some(bos) = tokenizer.bos_id {
            if prompt_tokens.first() != Some(&bos) {
                prompt_tokens.insert(0, bos);
            }
        }

        let t0 = Instant::now();
        backend.reset_cache();
        if prompt_tokens.len() > 1 {
            let prefill_tokens = &prompt_tokens[..prompt_tokens.len() - 1];
            print!(
                "\x1b[90m[prefilling {} prompt tokens...\x1b[0m",
                prefill_tokens.len()
            );
            let _ = io::stdout().flush();
            let _ = backend.prefill(prefill_tokens);
            let p_dur = t0.elapsed().as_secs_f64();
            let p_tok_s = if p_dur > 0.0 {
                prefill_tokens.len() as f64 / p_dur
            } else {
                0.0
            };
            println!(
                "\x1b[90m done ({:.2}s | {:.1} tok/s)]\x1b[0m",
                p_dur, p_tok_s
            );
        }

        print!("\x1b[1;32massistant>\x1b[0m ");
        let _ = io::stdout().flush();
        let t_gen_start = Instant::now();
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);
        let mut gen_tokens = 0usize;
        let mut generated_text = String::new();
        let max_gen = if is_base { 256 } else { 2048 };
        let mut rng_state = 0x853c49e6748fea9b_u64.wrapping_add(trimmed.len() as u64);

        for step in 0..max_gen {
            let gen_pos = prompt_tokens.len().saturating_sub(1) + step;
            // Linear congruential generator for uniform rng_unit in [0.0, 1.0)
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rng_unit = ((rng_state >> 33) as f32) / (1u64 << 31) as f32;

            let next_tok = match backend.step_generate(curr_token, gen_pos, &params, rng_unit) {
                Ok(t) => t,
                Err(_) => break,
            };
            curr_token = next_tok;

            let piece = tokenizer.decode(&[next_tok]);
            let is_eos = tokenizer.eos_id.map(|e| e == next_tok).unwrap_or(false)
                || piece.contains("<|im_end|>")
                || piece.contains("<|endoftext|>")
                || piece.contains("<|end_of_text|>")
                || piece.contains("<|user|>")
                || piece.contains("<|assistant|>");

            if is_eos {
                break;
            }

            if gen_tokens == 0
                && (piece == "\n" || piece == "\r" || piece == "\r\n" || piece.trim().is_empty())
            {
                continue;
            }

            generated_text.push_str(&piece);
            print!("{}", piece);
            let _ = io::stdout().flush();
            gen_tokens += 1;

            if generated_text.ends_with("<|user|>")
                || generated_text.ends_with("<|endoftext|>")
                || generated_text.ends_with("<|assistant|>")
            {
                break;
            }

            if is_base
                && gen_tokens > 4
                && (piece.contains("\nUser:")
                    || piece.contains("\ndef ")
                    || piece.contains("\nclass ")
                    || piece.contains("\n\n\n"))
            {
                break;
            }
        }

        let dur = t_gen_start.elapsed().as_secs_f64();
        let tok_s = if dur > 0.0 {
            gen_tokens as f64 / dur
        } else {
            0.0
        };
        println!(
            "\n\x1b[90m[{:.2}s generation | {:.1} tok/s | {} tokens]\x1b[0m",
            dur, tok_s, gen_tokens
        );

        let telem = backend.telemetry();
        if telem.is_moe {
            let dram_lat =
                telem.latencies_ns[versorc_tiering::MemoryTier::DramWarm as usize] as f64 / 1000.0;
            let zram_lat =
                telem.latencies_ns[versorc_tiering::MemoryTier::ZramCool as usize] as f64 / 1000.0;
            let nvme_lat =
                telem.latencies_ns[versorc_tiering::MemoryTier::NvmeCold as usize] as f64 / 1000.0;
            println!(
                "\x1b[36m[MoE Strata Telemetry] DRAM: {:.1} MB ({} hits) | ZRAM LZ4: {:.1} MB ({} hits, {} dem) | NVMe: {:.1} MB ({} hits, {} blks) | Lat: DRAM {:.1}µs, ZRAM {:.1}µs, NVMe {:.1}µs\x1b[0m\n",
                telem.dram_bytes_used as f64 / 1_048_576.0,
                telem.hits_dram_warm,
                telem.zram_bytes_used as f64 / 1_048_576.0,
                telem.hits_zram_cool,
                telem.demotions_to_zram,
                telem.bytes_read_nvme as f64 / 1_048_576.0,
                telem.hits_nvme_cold,
                telem.nvme_cold_blocks,
                dram_lat,
                zram_lat,
                nvme_lat,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::read_line_or_eof;
    use std::io::Cursor;

    #[test]
    fn test_single_piped_line_then_eof_terminates() {
        // Simulates `echo "hola" | versorc-ai chat`: one line, then EOF.
        let mut input = Cursor::new(b"hola\n".to_vec());
        assert_eq!(read_line_or_eof(&mut input), Some("hola\n".to_string()));
        assert_eq!(
            read_line_or_eof(&mut input),
            None,
            "EOF must return None so the REPL breaks instead of spinning"
        );
    }

    #[test]
    fn test_immediate_eof_returns_none() {
        let mut input = Cursor::new(Vec::new());
        assert_eq!(read_line_or_eof(&mut input), None);
    }

    #[test]
    fn test_multiple_lines_are_preserved_in_order() {
        let mut input = Cursor::new(b"one\ntwo\nthree".to_vec());
        assert_eq!(read_line_or_eof(&mut input), Some("one\n".to_string()));
        assert_eq!(read_line_or_eof(&mut input), Some("two\n".to_string()));
        assert_eq!(read_line_or_eof(&mut input), Some("three".to_string()));
        assert_eq!(read_line_or_eof(&mut input), None);
    }
}
