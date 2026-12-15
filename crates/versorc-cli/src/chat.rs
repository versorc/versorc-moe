// ============================================================================
// VERSORC-MOE CLI: INTERACTIVE IN-TERMINAL REPL CHAT (Zero HTTP / Zero Sockets)
// License: Apache-2.0
// ============================================================================

use std::io::{self, BufRead, Write};
use std::time::Instant;
use versorc_runtime::sampler::SamplingParams;
use versorc_runtime::tokenizer::Utf8StreamDecoder;

use crate::serve::{format_chat_prompt, ChatMessage};

/// Reads one line from `reader`.
///
/// Returns `None` on EOF (`Ok(0)`) or on an I/O error, which is the signal the
/// REPL uses to terminate.
fn read_line_or_eof<R: BufRead>(reader: &mut R) -> Option<String> {
    let mut buf = String::new();
    match reader.read_line(&mut buf) {
        Ok(0) => None,
        Ok(_) => Some(buf),
        Err(_) => None,
    }
}

pub fn handle_chat(args: &[String]) -> Result<(), String> {
    crate::print_banner();

    let model_path = args
        .iter()
        .position(|a| a == "--model" || a == "-m")
        .and_then(|idx| args.get(idx + 1))
        .map(|s| s.as_str())
        .or_else(|| {
            // Allow positional model path/tag: `versorc-moe chat model.vrc`
            args.first()
                .filter(|a| !a.starts_with('-'))
                .map(|s| s.as_str())
        });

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

    let ctx_size: usize = args
        .iter()
        .position(|a| {
            a == "--ctx"
                || a == "--ctx-size"
                || a == "-c"
                || a == "--context-size"
                || a == "--max-ctx"
        })
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);

    let max_tokens_opt: Option<usize> = args
        .iter()
        .position(|a| a == "--max-tokens" || a == "-mt")
        .and_then(|idx| args.get(idx + 1))
        .and_then(|s| s.parse().ok());

    if let Some(kv_mode) = args
        .iter()
        .position(|a| a == "--kv-cache")
        .and_then(|idx| args.get(idx + 1))
    {
        std::env::set_var("VERSORC_KV_CACHE", kv_mode);
    }

    let mut no_think = args.iter().any(|a| a == "--no-think");

    let (backend, tokenizer, model_filename) =
        match crate::serve::load_configured_backend_with_dram_and_ctx(
            model_path,
            gguf_path,
            cluster_spec,
            None,
            ctx_size,
        ) {
            Ok(t) => t,
            Err(e) => {
                return Err(format!(
                    "{}\nUsage: versorc-moe chat [<model.vrc|tag>] [-c 4096] [--kv-cache q8|f16|turboquant] [--no-think]\nTip: Run 'versorc-moe models' to see all available models.",
                    e
                ));
            }
        };

    println!("\n\x1b[32m╔══════════════════════════════════════════════════════════════════════════════╗\x1b[0m");
    println!("\x1b[32m║  VERSORC-MOE INTERACTIVE TERMINAL CHAT READY                                 ║\x1b[0m");
    println!("\x1b[32m║  Active Model: {:<61} ║\x1b[0m", model_filename);
    println!(
        "\x1b[32m║  Engine:       {:<61} ║\x1b[0m",
        if backend.is_moe() {
            "Multi-Tier Vulkan 1.3 MoE (VRAM + iGPU UMA + DDR5 + NVMe)"
        } else {
            "Dense INT4 VRC Engine"
        }
    );
    println!("\x1b[32m╚══════════════════════════════════════════════════════════════════════════════╝\x1b[0m\n");
    println!(
        "\x1b[90mCommands: /exit to quit | /reset to clear context | /think to toggle reasoning ({})\x1b[0m\n",
        if no_think { "direct mode" } else { "enabled" }
    );

    let lower_name = model_filename.to_lowercase();
    let is_olmoe = lower_name.contains("olmoe");
    let is_base = lower_name.contains("-base");
    let is_qwen3 = lower_name.contains("qwen3");
    let params = if is_olmoe {
        SamplingParams::new(0.2, 0.9, 1.1)
    } else {
        SamplingParams::new(0.0, 0.9, 1.05)
    };

    let mut history: Vec<ChatMessage> = vec![ChatMessage::text(
        "system",
        "You are a concise, helpful software engineering assistant.",
    )];

    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();

    loop {
        print!("\x1b[1;36muser>\x1b[0m ");
        let _ = io::stdout().flush();

        let user_input = match read_line_or_eof(&mut stdin_lock) {
            Some(line) => line,
            None => {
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
            history.truncate(1);
            println!("\x1b[33m[Context Cleared]\x1b[0m\n");
            continue;
        }

        if trimmed == "/think" {
            no_think = !no_think;
            println!(
                "\x1b[33m[Reasoning mode: {}]\x1b[0m\n",
                if no_think { "direct (--no-think)" } else { "enabled" }
            );
            continue;
        }

        let prompt_str = if is_base {
            format!("User: {}\nAssistant: ", trimmed)
        } else {
            history.push(ChatMessage::text("user", trimmed));
            let mut formatted = format_chat_prompt(&tokenizer, &model_filename, &history, None);
            if is_qwen3 && no_think && !formatted.ends_with("</think>\n\n") {
                formatted.push_str("<think>\n\n</think>\n\n");
            }
            formatted
        };

        let mut prompt_tokens = tokenizer.encode(&prompt_str);
        if let Some(bos) = tokenizer.bos_id {
            if prompt_tokens.first() != Some(&bos) {
                prompt_tokens.insert(0, bos);
            }
        }
        if prompt_tokens.is_empty() {
            continue;
        }

        let t0 = Instant::now();
        let (prefill_pos, reused_tokens) = if prompt_tokens.len() > 1 {
            print!(
                "\x1b[90m[prefilling {} prompt tokens...\x1b[0m",
                prompt_tokens.len().saturating_sub(1)
            );
            let _ = io::stdout().flush();
            let (pos, reused) = backend.prefill_cached_exact(&prompt_tokens)?;
            let p_dur = t0.elapsed().as_secs_f64();
            let processed = prompt_tokens.len().saturating_sub(1).saturating_sub(reused);
            let p_tok_s = if p_dur > 0.0 && processed > 0 {
                processed as f64 / p_dur
            } else {
                0.0
            };
            if reused > 0 {
                println!(
                    "\x1b[90m done ({:.2}s | {:.1} tok/s | {} cached)]\x1b[0m",
                    p_dur, p_tok_s, reused
                );
            } else {
                println!(
                    "\x1b[90m done ({:.2}s | {:.1} tok/s)]\x1b[0m",
                    p_dur, p_tok_s
                );
            }
            (pos, reused)
        } else {
            backend.reset_cache();
            (0, 0)
        };
        let _ = reused_tokens;

        print!("\x1b[1;32massistant>\x1b[0m ");
        let _ = io::stdout().flush();
        let t_gen_start = Instant::now();
        let mut curr_token = *prompt_tokens.last().unwrap_or(&1);
        let mut gen_tokens = 0usize;
        let mut generated_text = String::new();
        let max_gen = max_tokens_opt.unwrap_or(if is_base { 256 } else { 2048 });
        let mut rng_state = 0x853c49e6748fea9b_u64.wrapping_add(trimmed.len() as u64);
        let mut utf8_decoder = Utf8StreamDecoder::new();

        for step in 0..max_gen {
            let gen_pos = prefill_pos + step;
            rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rng_unit = ((rng_state >> 33) as f32) / (1u64 << 31) as f32;

            let next_tok = match backend.step_generate(curr_token, gen_pos, &params, rng_unit) {
                Ok(t) => t,
                Err(_) => break,
            };
            curr_token = next_tok;

            let raw_piece = tokenizer.decode(&[next_tok]);
            let is_eos = tokenizer.eos_id.map(|e| e == next_tok).unwrap_or(false)
                || raw_piece.contains("<|im_end|>")
                || raw_piece.contains("<|endoftext|>")
                || raw_piece.contains("<|end_of_text|>")
                || raw_piece.contains("<|user|>")
                || raw_piece.contains("<|assistant|>");

            if is_eos {
                let tail = utf8_decoder.flush_lossy();
                if !tail.is_empty() {
                    generated_text.push_str(&tail);
                    print!("{}", tail);
                    let _ = io::stdout().flush();
                }
                break;
            }

            let piece = utf8_decoder.push_token(&tokenizer, next_tok);
            if gen_tokens == 0 && piece.trim().is_empty() {
                continue;
            }

            if !piece.is_empty() {
                generated_text.push_str(&piece);
                print!("{}", piece);
                let _ = io::stdout().flush();
            }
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

        if !is_base && !generated_text.trim().is_empty() {
            // Strip `<think>...</think>` blocks from stored history to preserve KV budget on next turn
            let clean_reply = if let Some(idx) = generated_text.rfind("</think>") {
                generated_text[idx + "</think>".len()..].trim().to_string()
            } else {
                generated_text.trim().to_string()
            };
            history.push(ChatMessage::text("assistant", clean_reply));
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

        if let Some(strata_line) = backend.silicon_strata_summary() {
            println!("\x1b[36m[Strata Telemetry] {}\x1b[0m\n", strata_line);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::read_line_or_eof;
    use std::io::Cursor;

    #[test]
    fn test_single_piped_line_then_eof_terminates() {
        let mut input = Cursor::new(b"hello\n".to_vec());
        assert_eq!(read_line_or_eof(&mut input), Some("hello\n".to_string()));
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
