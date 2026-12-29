// ============================================================================
// VERSORC-RUNTIME: UNIFIED GENERATION STREAM & THINK-TAG STATE MACHINE
// License: Apache-2.0
// ============================================================================

//! Shared token-budget calculation and incremental `<think>...</think>` parser
//! consumed by OpenAI/Anthropic HTTP handlers, interactive chat, TUI, and agent.

/// Reason a generation turn stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }

    pub fn as_anthropic_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "end_turn",
            Self::Length => "max_tokens",
            Self::ToolCalls => "tool_use",
        }
    }
}

/// Summary timing metrics attached to stream completion.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InferenceTimings {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub ttft_ms: f64,
}

/// Typed event emitted during streaming autoregressive generation.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolCallComplete { name: String, arguments: String },
    KvCompacted { dropped_tokens: usize, retained_tokens: usize },
    Finished { finish_reason: FinishReason, timings: InferenceTimings },
}

/// Computes the effective generation token limit directly from the model's context
/// capacity and the caller's request — without artificial `512`/`4096` hard caps.
#[inline]
pub fn compute_effective_max_gen(
    requested: Option<usize>,
    default_tokens: usize,
    max_ctx: usize,
    prompt_len: usize,
) -> usize {
    let available = max_ctx.saturating_sub(prompt_len);
    requested.unwrap_or(default_tokens).min(available).max(1)
}

/// Incremental parser separating `<think>...</think>` reasoning spans from visible
/// assistant content even when XML tags split arbitrarily across token boundaries.
#[derive(Debug, Default)]
pub struct ThinkStreamParser {
    in_think: bool,
    pending: String,
}

impl ThinkStreamParser {
    pub const OPEN_TAG: &'static str = "<think>";
    pub const CLOSE_TAG: &'static str = "</think>";

    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true if the parser is currently inside an unclosed `<think>` block.
    #[inline]
    pub fn in_think_block(&self) -> bool {
        self.in_think
    }

    /// Pushes a decoded UTF-8 chunk and returns `(reasoning_delta, content_delta)`.
    pub fn push(&mut self, chunk: &str) -> (String, String) {
        self.pending.push_str(chunk);
        let mut reasoning = String::new();
        let mut content = String::new();
        self.drain(false, &mut reasoning, &mut content);
        (reasoning, content)
    }

    /// Flushes any buffered partial tag text at end-of-stream.
    pub fn finish(&mut self) -> (String, String) {
        let mut reasoning = String::new();
        let mut content = String::new();
        self.drain(true, &mut reasoning, &mut content);
        (reasoning, content)
    }

    /// Convenience helper splitting a completed response string into `(reasoning, content)`.
    pub fn split_complete(text: &str) -> (String, String) {
        let mut p = Self::new();
        let (mut r, mut c) = p.push(text);
        let (rt, ct) = p.finish();
        r.push_str(&rt);
        c.push_str(&ct);
        (r, c)
    }

    fn drain(&mut self, eof: bool, reasoning: &mut String, content: &mut String) {
        loop {
            let tag = if self.in_think {
                Self::CLOSE_TAG
            } else {
                Self::OPEN_TAG
            };

            if let Some(idx) = self.pending.find(tag) {
                let before = &self.pending[..idx];
                if self.in_think {
                    reasoning.push_str(before);
                } else {
                    content.push_str(before);
                }
                let after_idx = idx + tag.len();
                self.pending.drain(..after_idx);
                self.in_think = !self.in_think;
                continue;
            }

            if eof {
                if self.in_think {
                    reasoning.push_str(&self.pending);
                } else {
                    content.push_str(&self.pending);
                }
                self.pending.clear();
                break;
            }

            // Hold back only the longest suffix matching a proper prefix of `tag`.
            let hold = longest_tag_prefix_suffix(&self.pending, tag);
            let safe_len = self.pending.len() - hold;
            if safe_len > 0 {
                let mut end = safe_len;
                while end > 0 && !self.pending.is_char_boundary(end) {
                    end -= 1;
                }
                if end > 0 {
                    let emit = &self.pending[..end];
                    if self.in_think {
                        reasoning.push_str(emit);
                    } else {
                        content.push_str(emit);
                    }
                    self.pending.drain(..end);
                }
            }
            break;
        }
    }
}

fn longest_tag_prefix_suffix(buf: &str, tag: &str) -> usize {
    let max_check = buf.len().min(tag.len().saturating_sub(1));
    for k in (1..=max_check).rev() {
        if buf.ends_with(&tag[..k]) {
            return k;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_effective_max_gen_respects_context_not_arbitrary_caps() {
        assert_eq!(compute_effective_max_gen(Some(12000), 2048, 65536, 1000), 12000);
        assert_eq!(compute_effective_max_gen(Some(100000), 2048, 65536, 1000), 64536);
        assert_eq!(compute_effective_max_gen(None, 8192, 16384, 2000), 8192);
        assert_eq!(compute_effective_max_gen(Some(500), 2048, 4096, 4096), 1);
    }

    #[test]
    fn test_think_stream_parser_split_tags_across_chunks() {
        let mut p = ThinkStreamParser::new();
        let chunks = ["<th", "ink>step ", "one</th", "ink>Final ", "answer."];
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in chunks {
            let (r, c) = p.push(ch);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (rt, ct) = p.finish();
        reasoning.push_str(&rt);
        content.push_str(&ct);
        assert_eq!(reasoning, "step one");
        assert_eq!(content, "Final answer.");
    }

    #[test]
    fn test_think_stream_parser_unclosed_and_plain() {
        assert_eq!(
            ThinkStreamParser::split_complete("plain reply with 2 < 3"),
            ("".to_string(), "plain reply with 2 < 3".to_string())
        );
        assert_eq!(
            ThinkStreamParser::split_complete("<think>partial chain"),
            ("partial chain".to_string(), "".to_string())
        );
        assert_eq!(
            ThinkStreamParser::split_complete("<think>a</think>mid<think>b</think>end"),
            ("ab".to_string(), "midend".to_string())
        );
    }
}
