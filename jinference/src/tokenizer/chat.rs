use minijinja::value::Serde;
use minijinja::{context, AutoEscape, Environment, UndefinedBehavior};
use minijinja_contrib::pycompat::unknown_method_callback;
use serde::Serialize;

const TEMPLATE: &str = include_str!("qwen3_chat_template.jinja");
const TEMPLATE_NAME: &str = "qwen3";

#[derive(Clone, Copy)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

pub struct Message {
    pub role: Role,
    pub content: String,
}

pub struct ChatTemplate {
    env: Environment<'static>,
}

#[derive(Serialize)]
struct TemplateMessage<'a> {
    role: &'a str,
    content: &'a str,
}

impl Default for ChatTemplate {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatTemplate {
    pub fn new() -> Self {
        let mut env = Environment::new();
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_undefined_behavior(UndefinedBehavior::Chainable);
        env.set_unknown_method_callback(unknown_method_callback);
        env.add_template(TEMPLATE_NAME, TEMPLATE)
            .expect("qwen3 chat template");
        Self { env }
    }

    pub fn apply_chat_template(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, minijinja::Error> {
        let view: Vec<TemplateMessage> = messages
            .iter()
            .map(|message| TemplateMessage {
                role: role_name(message.role),
                content: &message.content,
            })
            .collect();
        self.env.get_template(TEMPLATE_NAME)?.render(context! {
            messages => Serde(&view),
            add_generation_prompt,
            enable_thinking,
        })
    }
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}
