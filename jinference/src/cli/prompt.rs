use std::error::Error;

use jinference::encode;
use jinference::tokenizer::added::AddedTokens;
use jinference::tokenizer::bpe::Bpe;
use jinference::tokenizer::cache::PieceCache;
use jinference::tokenizer::chat::{ChatTemplate, Message, Role};
use jinference::tokenizer::loader::Tokenizer;

pub struct PromptEncoder {
    added: AddedTokens,
    bpe: Bpe,
    template: ChatTemplate,
}

impl PromptEncoder {
    pub fn new(tokenizer: &Tokenizer) -> Self {
        Self {
            added: AddedTokens::new(&tokenizer.added_tokens),
            bpe: Bpe::new(&tokenizer.model.vocab, &tokenizer.model.merges),
            template: ChatTemplate::new(),
        }
    }

    pub fn encode_prompt(&self, prompt: &str, raw: bool) -> Result<Vec<u32>, Box<dyn Error>> {
        if raw {
            Ok(self.encode_text(prompt))
        } else {
            self.encode_user_turn(prompt, true)
        }
    }

    pub fn encode_user_turn(
        &self,
        content: &str,
        thinking: bool,
    ) -> Result<Vec<u32>, Box<dyn Error>> {
        let message = Message {
            role: Role::User,
            content: content.to_string(),
        };
        let text = self
            .template
            .apply_chat_template(&[message], true, thinking)?;
        Ok(self.encode_text(&text))
    }

    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        encode(&self.added, &self.bpe, &mut PieceCache::new(), text)
    }
}
