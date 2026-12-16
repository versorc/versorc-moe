// ============================================================================
// VERSORC-RUNTIME: LLGUIDANCE GRAMMAR CONSTRAINT ENGINE
// License: Apache-2.0
//
// Fast structured output generation (JSON Schema, Tools, Regex, Lark)
// Enforces mathematical validity at the logit level, preventing malformed
// JSON, hallucinated keys, and syntax corruption (e.g. Python booleans).
// ============================================================================

use crate::runtime::tokenizer::VersorCTokenizer;
use llguidance::{api::TopLevelGrammar, Constraint, ParserFactory};
use std::sync::Arc;
use toktrie::TokEnv;

/// Reusable grammar engine holding compiled tokenizer state and parser factory.
#[derive(Clone)]
pub struct GrammarEngine {
    factory: Arc<ParserFactory>,
    tok_env: TokEnv,
}

impl GrammarEngine {
    /// Initializes the grammar engine from a VersorCTokenizer.
    pub fn new(tokenizer: &VersorCTokenizer) -> Result<Self, String> {
        let tok_env = tokenizer.to_tok_env();
        Self::from_tok_env(tok_env)
    }

    /// Initializes the grammar engine from an existing TokEnv.
    pub fn from_tok_env(tok_env: TokEnv) -> Result<Self, String> {
        let factory = ParserFactory::new_simple(&tok_env)
            .map_err(|e| format!("Failed to create ParserFactory: {}", e))?;
        Ok(Self {
            factory: Arc::new(factory),
            tok_env,
        })
    }

    pub fn factory(&self) -> &ParserFactory {
        &self.factory
    }

    pub fn tok_env(&self) -> &TokEnv {
        &self.tok_env
    }
}

/// Active per-request grammar constraint state machine.
pub struct GrammarConstraint {
    constraint: Constraint,
    stopped: bool,
}

impl GrammarConstraint {
    /// Creates a constraint from an arbitrary JSON Schema Value.
    pub fn from_json_schema(
        engine: &GrammarEngine,
        schema: serde_json::Value,
    ) -> Result<Self, String> {
        let grammar = TopLevelGrammar::from_json_schema(schema);
        let parser = engine
            .factory()
            .create_parser(grammar)
            .map_err(|e| format!("Failed to create parser from JSON schema: {}", e))?;
        Ok(Self {
            constraint: Constraint::new(parser),
            stopped: false,
        })
    }

    /// Builds the combined OpenAI tool-call JSON Schema for a list of tool definitions.
    fn build_tools_schema(tools: &[serde_json::Value]) -> Result<serde_json::Value, String> {
        if tools.is_empty() {
            return Err("Cannot create tool constraint from empty tools list".to_string());
        }

        let mut variants = Vec::with_capacity(tools.len());
        for tool in tools {
            let func = tool.get("function").unwrap_or(tool);
            let name = func
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("unknown");
            let params = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type": "object"}));

            let variant = serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "const": name },
                    "arguments": params
                },
                "required": ["name", "arguments"],
                "additionalProperties": false
            });
            variants.push(variant);
        }

        Ok(if variants.len() == 1 {
            variants.remove(0)
        } else {
            serde_json::json!({
                "anyOf": variants
            })
        })
    }

    /// Creates a constraint for a set of tool definitions (`tool_choice: "required"`).
    /// Builds a schema where the model must emit:
    /// `{"name": "<tool_name>", "arguments": <tool_arguments>}`
    pub fn from_tools_schema(
        engine: &GrammarEngine,
        tools: &[serde_json::Value],
    ) -> Result<Self, String> {
        let schema = Self::build_tools_schema(tools)?;
        Self::from_json_schema(engine, schema)
    }

    /// Creates an optional tool-call constraint (`tool_choice: "auto"`):
    /// any response starting with `{` must conform to the OpenAI tools JSON schema,
    /// while conversational prose and code snippets starting with non-`{` remain unconstrained.
    pub fn from_tools_schema_auto(
        engine: &GrammarEngine,
        tools: &[serde_json::Value],
    ) -> Result<Self, String> {
        let schema = Self::build_tools_schema(tools)?;
        let schema_str = serde_json::to_string(&schema)
            .map_err(|e| format!("Failed to serialize auto tool schema: {}", e))?;
        let lark = format!(
            "start: direct_tool | prose_response\n\
             direct_tool: /\\s*/ tool_json /\\s*/\n\
             prose_response: PROSE\n\
             tool_json: %json {}\n\
             PROSE: /\\s*[^\\{{\\s](\\n|.)*/\n",
            schema_str
        );
        Self::from_lark(engine, lark)
    }

    /// Creates a constraint from a Lark grammar specification string.
    pub fn from_lark(engine: &GrammarEngine, lark: String) -> Result<Self, String> {
        let grammar = TopLevelGrammar::from_lark(lark);
        let parser = engine
            .factory()
            .create_parser(grammar)
            .map_err(|e| format!("Failed to create parser from Lark grammar: {}", e))?;
        Ok(Self {
            constraint: Constraint::new(parser),
            stopped: false,
        })
    }

    /// Computes the valid token mask and applies it directly to logits in-place.
    /// Sets `logits[t] = f32::NEG_INFINITY` for any token `t` disallowed by the grammar.
    /// Returns `Ok(true)` if the grammar reached a stop state (generation complete),
    /// or `Ok(false)` if generation should continue.
    pub fn apply_mask(&mut self, logits: &mut [f32]) -> Result<bool, String> {
        if self.stopped {
            return Ok(true);
        }

        let step_res = match self.constraint.compute_mask() {
            Ok(res) => res,
            Err(e) => {
                // If compute_mask fails due to stop state reached, mark stopped
                self.stopped = true;
                return Err(format!("Constraint compute_mask error: {}", e));
            }
        };

        if step_res.is_stop() {
            self.stopped = true;
            return Ok(true);
        }

        if let Some(mask) = &step_res.sample_mask {
            for (tok, val) in logits.iter_mut().enumerate() {
                if !mask.is_allowed(tok as u32) {
                    *val = f32::NEG_INFINITY;
                }
            }
        }

        Ok(false)
    }

    /// Commits a sampled token into the constraint state machine.
    pub fn commit_token(&mut self, token: u32) -> Result<bool, String> {
        if self.stopped {
            return Ok(true);
        }

        match self.constraint.commit_token(Some(token)) {
            Ok(commit_res) => {
                if commit_res.stop {
                    self.stopped = true;
                    return Ok(true);
                }
                Ok(false)
            }
            Err(e) => {
                self.stopped = true;
                Err(format!("Constraint commit_token error: {}", e))
            }
        }
    }

    /// Returns true if the grammar has reached an accepting/terminal stop state.
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }
}
