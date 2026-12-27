//! Chat prompt templates for OpenAI-style `messages`.
//!
//! Auto-detection prefers tokenizer special tokens, then model architecture:
//! ChatML (SmolLM2 / Qwen), Llama 3, Gemma, otherwise a plain fallback.

use bitllm_runtime::Architecture;
use bitllm_tokenizer::BpeTokenizer;

use crate::api::ChatMessage;

/// CLI / config selector for chat formatting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    Auto,
    ChatMl,
    Llama3,
    Gemma,
    BitNet,
    Plain,
}

impl ChatTemplateKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "chatml" | "chat_ml" | "qwen" | "smollm" | "smollm2" => Ok(Self::ChatMl),
            "llama3" | "llama-3" | "llama" => Ok(Self::Llama3),
            "gemma" => Ok(Self::Gemma),
            "bitnet" => Ok(Self::BitNet),
            "plain" | "none" => Ok(Self::Plain),
            other => Err(format!(
                "unknown chat template '{other}' (expected auto|chatml|llama3|gemma|bitnet|plain)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ChatMl => "chatml",
            Self::Llama3 => "llama3",
            Self::Gemma => "gemma",
            Self::BitNet => "bitnet",
            Self::Plain => "plain",
        }
    }

    /// Resolve `auto` using tokenizer special tokens, then architecture.
    pub fn resolve(self, tokenizer: &BpeTokenizer, architecture: &Architecture) -> Self {
        if self != Self::Auto {
            return self;
        }
        if tokenizer_has(tokenizer, "<|im_start|>") {
            return Self::ChatMl;
        }
        if tokenizer_has(tokenizer, "<|start_header_id|>") {
            return Self::Llama3;
        }
        if tokenizer_has(tokenizer, "<start_of_turn>") {
            return Self::Gemma;
        }
        if matches!(architecture, Architecture::BitNet) {
            return Self::BitNet;
        }
        match architecture {
            Architecture::Qwen2 | Architecture::Qwen3 => Self::ChatMl,
            Architecture::Gemma => Self::Gemma,
            Architecture::Llama | Architecture::Mistral => Self::Llama3,
            Architecture::BitNet => Self::BitNet,
            _ => Self::Plain,
        }
    }
}

fn tokenizer_has(tokenizer: &BpeTokenizer, token: &str) -> bool {
    let ids = tokenizer.encode(token);
    ids.len() == 1 && tokenizer.decode(&ids).ok().as_deref() == Some(token)
}

/// Format `messages` according to `kind`. `kind` must already be resolved
/// (not [`ChatTemplateKind::Auto`]).
pub fn format_chat(messages: &[ChatMessage], kind: ChatTemplateKind) -> String {
    match kind {
        ChatTemplateKind::ChatMl | ChatTemplateKind::Auto => format_chatml(messages),
        ChatTemplateKind::Llama3 => format_llama3(messages),
        ChatTemplateKind::Gemma => format_gemma(messages),
        ChatTemplateKind::BitNet => format_bitnet(messages),
        ChatTemplateKind::Plain => format_plain(messages),
    }
}

/// Whether the template already embeds a BOS marker, so the tokenizer should
/// not add another.
pub fn template_adds_bos(kind: ChatTemplateKind) -> bool {
    matches!(kind, ChatTemplateKind::Llama3)
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn format_llama3(messages: &[ChatMessage]) -> String {
    let mut out = String::from("<|begin_of_text|>");
    for msg in messages {
        out.push_str("<|start_header_id|>");
        out.push_str(&msg.role);
        out.push_str("<|end_header_id|>\n\n");
        out.push_str(&msg.content);
        out.push_str("<|eot_id|>");
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    out
}

fn format_gemma(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    let mut pending_system = String::new();
    for msg in messages {
        match msg.role.as_str() {
            "system" => {
                if !pending_system.is_empty() {
                    pending_system.push('\n');
                }
                pending_system.push_str(&msg.content);
            }
            "assistant" | "model" => {
                out.push_str("<start_of_turn>model\n");
                out.push_str(&msg.content);
                out.push_str("<end_of_turn>\n");
            }
            _ => {
                out.push_str("<start_of_turn>user\n");
                if !pending_system.is_empty() {
                    out.push_str(&pending_system);
                    out.push('\n');
                    pending_system.clear();
                }
                out.push_str(&msg.content);
                out.push_str("<end_of_turn>\n");
            }
        }
    }
    if !pending_system.is_empty() {
        out.push_str("<start_of_turn>user\n");
        out.push_str(&pending_system);
        out.push_str("<end_of_turn>\n");
    }
    out.push_str("<start_of_turn>model\n");
    out
}

fn format_bitnet(messages: &[ChatMessage]) -> String {
    // Matches microsoft/BitNet-b1.58-2B-4T tokenizer_config.json:
    // `{Role}: {content}<|eot_id|>` then `Assistant: ` for generation.
    let mut out = String::new();
    for msg in messages {
        let role = {
            let mut chars = msg.role.chars();
            match chars.next() {
                Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        };
        out.push_str(&role);
        out.push_str(": ");
        out.push_str(msg.content.trim());
        out.push_str("<|eot_id|>");
    }
    out.push_str("Assistant: ");
    out
}

fn format_plain(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push('\n');
    }
    prompt
}

/// Find the earliest stop-sequence match in `text`. Returns the byte index
/// of the match (text before the stop sequence is the visible completion).
pub fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min()
}

/// Longest prefix of any stop sequence that is also a suffix of `text`.
/// Used to hold back streamed tokens that might complete a stop string.
pub fn stop_holdback_len(text: &str, stops: &[String]) -> usize {
    let mut hold = 0usize;
    for stop in stops {
        if stop.is_empty() {
            continue;
        }
        let max = stop.len().min(text.len());
        for n in (1..=max).rev() {
            if text.ends_with(&stop[..n]) {
                hold = hold.max(n);
                break;
            }
        }
    }
    hold
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn chatml_wraps_roles_and_opens_assistant() {
        let prompt = format_chat(
            &[msg("system", "You are helpful."), msg("user", "Hi")],
            ChatTemplateKind::ChatMl,
        );
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn llama3_uses_header_tokens() {
        let prompt = format_chat(&[msg("user", "Hi")], ChatTemplateKind::Llama3);
        assert!(prompt.starts_with("<|begin_of_text|>"));
        assert!(prompt.contains("<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"));
        assert!(prompt.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn gemma_maps_assistant_to_model_and_folds_system() {
        let prompt = format_chat(
            &[msg("system", "Be brief."), msg("user", "Hi")],
            ChatTemplateKind::Gemma,
        );
        assert!(prompt.contains("<start_of_turn>user\nBe brief.\nHi<end_of_turn>\n"));
        assert!(prompt.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn plain_keeps_legacy_role_lines() {
        let prompt = format_chat(&[msg("user", "Hello")], ChatTemplateKind::Plain);
        assert_eq!(prompt, "user\nHello\n");
    }

    #[test]
    fn parse_accepts_cli_names() {
        assert_eq!(
            ChatTemplateKind::parse("auto").unwrap(),
            ChatTemplateKind::Auto
        );
        assert_eq!(
            ChatTemplateKind::parse("chatml").unwrap(),
            ChatTemplateKind::ChatMl
        );
        assert_eq!(
            ChatTemplateKind::parse("llama3").unwrap(),
            ChatTemplateKind::Llama3
        );
        assert!(ChatTemplateKind::parse("nope").is_err());
    }

    #[test]
    fn stop_find_and_holdback() {
        let stops = vec!["END".to_string(), "STOP".to_string()];
        assert_eq!(find_stop("hello END there", &stops), Some(6));
        assert_eq!(stop_holdback_len("hello EN", &stops), 2);
        assert_eq!(stop_holdback_len("hello", &stops), 0);
    }

    #[test]
    fn auto_detects_architecture() {
        let tok = BpeTokenizer::from_vocab_and_merges(
            std::collections::HashMap::from([("a".to_string(), 0u32)]),
            vec![],
        );
        assert_eq!(
            ChatTemplateKind::Auto.resolve(&tok, &Architecture::Qwen2),
            ChatTemplateKind::ChatMl
        );
        assert_eq!(
            ChatTemplateKind::Auto.resolve(&tok, &Architecture::Gemma),
            ChatTemplateKind::Gemma
        );
        assert_eq!(
            ChatTemplateKind::Auto.resolve(&tok, &Architecture::Llama),
            ChatTemplateKind::Llama3
        );
        assert_eq!(
            ChatTemplateKind::Auto.resolve(&tok, &Architecture::Gpt2),
            ChatTemplateKind::Plain
        );
    }
}
