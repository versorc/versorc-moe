//! Deterministic `tool_choice = "auto"` `llguidance` grammar mask verification.
//!
//! Ensures `GrammarConstraint::from_tools_schema_auto` permits both valid JSON
//! tool invocations AND arbitrary non-`{` natural language prose, while
//! masking out tokens that would open malformed JSON or unknown tool names.

use serde_json::json;
use versorc_moe::runtime::{GrammarConstraint, GrammarEngine, VersorCTokenizer};

#[test]
fn test_tool_choice_auto_allows_valid_json_or_prose_and_masks_invalid_tool() {
    let tokenizer = VersorCTokenizer::new_byte_fallback();
    let engine = GrammarEngine::new(&tokenizer).expect("GrammarEngine::new must succeed");
    let vocab_size = engine.tok_env().tok_trie().vocab_size();

    let tools = vec![json!({
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"],
            "additionalProperties": false
        }
    })];

    let check_sequence_allowed = |text: &str| -> Result<(), String> {
        let mut constraint = GrammarConstraint::from_tools_schema_auto(&engine, &tools)
            .expect("from_tools_schema_auto must compile Lark + JSON schema grammar");
        for &b in text.as_bytes() {
            let tok = b as u32;
            let mut logits = vec![0.0f32; vocab_size];
            let stopped = constraint.apply_mask(&mut logits)?;
            if stopped {
                return Err(format!("grammar stopped early before byte {:?}", b as char));
            }
            if !logits[tok as usize].is_finite() {
                return Err(format!("byte {:?} was masked out", b as char));
            }
            let _ = constraint.commit_token(tok)?;
        }
        Ok(())
    };

    // 1. Valid tool-call JSON matching the schema must pass every step unmasked.
    let valid_tool_json = r#"{"name":"get_weather","arguments":{"city":"Monterrey"}}"#;
    assert!(
        check_sequence_allowed(valid_tool_json).is_ok(),
        "valid tool JSON must remain unmasked under tool_choice=auto"
    );

    // 2. Non-`{` prose response must ALSO remain unmasked under tool_choice=auto.
    let valid_prose = "Sure, I can answer that directly without invoking any tool.";
    assert!(
        check_sequence_allowed(valid_prose).is_ok(),
        "natural language prose must remain unmasked under tool_choice=auto"
    );

    // 3. Once generation starts with `{`, malformed/hallucinated tool JSON must be blocked.
    let invalid_tool_prefix = r#"{"name":"delete_all_files""#;
    assert!(
        check_sequence_allowed(invalid_tool_prefix).is_err(),
        "unknown tool name `delete_all_files` after `{{` must be masked out"
    );

    // 4. Schema violation (`unknown_key` disallowed by additionalProperties=false) must be masked.
    let invalid_args_prefix = r#"{"name":"get_weather","arguments":{"unknown_key":1}}"#;
    assert!(
        check_sequence_allowed(invalid_args_prefix).is_err(),
        "disallowed argument key must be masked out by schema"
    );
}
