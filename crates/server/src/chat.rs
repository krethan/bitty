//! Architecture-aware chat templates for OpenAI-style messages.

use crate::api::ChatMessage;
use bitllm_runtime::ModelConfig;

/// Detected chat-template family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplateKind {
    Llama3,
    ChatMl,
    Gemma,
    Plain,
}

impl ChatTemplateKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llama3 => "llama3",
            Self::ChatMl => "chatml",
            Self::Gemma => "gemma",
            Self::Plain => "plain",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "llama3" | "llama" => Some(Self::Llama3),
            "chatml" | "qwen" | "qwen2" => Some(Self::ChatMl),
            "gemma" | "gemma2" => Some(Self::Gemma),
            "plain" | "raw" => Some(Self::Plain),
            "auto" => None,
            _ => None,
        }
    }
}

/// Pick a chat template from architecture (and optional override).
pub fn detect_chat_template(config: &ModelConfig, override_name: Option<&str>) -> ChatTemplateKind {
    if let Some(name) = override_name {
        if name != "auto" {
            if let Some(kind) = ChatTemplateKind::parse(name) {
                return kind;
            }
        }
    }
    match config.chat_template_kind() {
        "chatml" => ChatTemplateKind::ChatMl,
        "gemma" => ChatTemplateKind::Gemma,
        "llama3" => ChatTemplateKind::Llama3,
        _ => ChatTemplateKind::Plain,
    }
}

/// Render OpenAI chat messages with the selected template, including the
/// assistant generation prefix.
pub fn apply_chat_template(messages: &[ChatMessage], kind: ChatTemplateKind) -> String {
    match kind {
        ChatTemplateKind::Llama3 => llama3_chat(messages),
        ChatTemplateKind::ChatMl => chatml_chat(messages),
        ChatTemplateKind::Gemma => gemma_chat(messages),
        ChatTemplateKind::Plain => plain_chat(messages),
    }
}

/// Wrap a raw user prompt as a single-turn chat.
pub fn wrap_user_prompt(prompt: &str, kind: ChatTemplateKind) -> String {
    apply_chat_template(
        &[ChatMessage {
            role: "user".to_string(),
            content: prompt.to_string(),
        }],
        kind,
    )
}

fn llama3_chat(messages: &[ChatMessage]) -> String {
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

fn chatml_chat(messages: &[ChatMessage]) -> String {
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

fn gemma_chat(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = if msg.role == "assistant" {
            "model"
        } else {
            msg.role.as_str()
        };
        out.push_str("<start_of_turn>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<end_of_turn>\n");
    }
    out.push_str("<start_of_turn>model\n");
    out
}

fn plain_chat(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push('\n');
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitllm_runtime::config::Architecture;

    fn cfg(arch: Architecture) -> ModelConfig {
        ModelConfig {
            architecture: arch,
            ..ModelConfig::tiny_test()
        }
    }

    #[test]
    fn detects_templates_for_llama_qwen_gemma() {
        assert_eq!(
            detect_chat_template(&cfg(Architecture::Llama), None),
            ChatTemplateKind::Llama3
        );
        assert_eq!(
            detect_chat_template(&cfg(Architecture::Qwen2), None),
            ChatTemplateKind::ChatMl
        );
        assert_eq!(
            detect_chat_template(&cfg(Architecture::Gemma), None),
            ChatTemplateKind::Gemma
        );
    }

    #[test]
    fn llama3_template_wraps_user_turn() {
        let text = wrap_user_prompt("Hello", ChatTemplateKind::Llama3);
        assert!(text.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(text.contains("Hello"));
        assert!(text.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn chatml_template_wraps_user_turn() {
        let text = wrap_user_prompt("Hello", ChatTemplateKind::ChatMl);
        assert!(text.contains("<|im_start|>user\nHello<|im_end|>"));
        assert!(text.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn gemma_template_wraps_user_turn() {
        let text = wrap_user_prompt("Hello", ChatTemplateKind::Gemma);
        assert!(text.contains("<start_of_turn>user\nHello<end_of_turn>"));
        assert!(text.ends_with("<start_of_turn>model\n"));
    }
}
