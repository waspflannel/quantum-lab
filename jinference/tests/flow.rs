use std::path::PathBuf;

use jinference::encode;
use jinference::tokenizer::added::{AddedToken, AddedTokens};
use jinference::tokenizer::bpe::Bpe;
use jinference::tokenizer::cache::PieceCache;
use jinference::tokenizer::chat::{ChatTemplate, Message, Role};
use jinference::tokenizer::decode::Decoder;
use jinference::tokenizer::loader::{load, Tokenizer};

const CASES: &[(&str, &[u32])] = &[
    ("Hello world 123", &[9707, 1879, 220, 16, 17, 18]),
    (
        "<|im_start|>user\nHi!<|im_end|>",
        &[151644, 872, 198, 13048, 0, 151645],
    ),
    ("héllo  café 😀", &[71, 18503, 385, 220, 51950, 90316]),
    ("I'm   done.\n\n", &[40, 2776, 256, 2814, 382]),
    ("日本語", &[101059, 102819]),
    ("café", &[924, 58858]),
    ("cafe\u{0301}", &[924, 58858]),
    ("Hello\r\nworld", &[9707, 319, 14615]),
    (" <|endoftext|> ", &[220, 151643, 220]),
    ("<think>\n</think>", &[151667, 198, 151668]),
    (
        "fn main() {\n    println!(\"hi\");\n}",
        &[8822, 1887, 368, 341, 262, 13751, 17223, 6023, 797, 92],
    ),
];

#[test]
fn tokenizer_flow_matches_documented_ids() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/tokenizer.json");
    let loaded = load(&path).expect("load tokenizer");
    assert_eq!(loaded.model.vocab.len(), 151_643);
    assert_eq!(loaded.model.merges.len(), 151_387);
    assert_eq!(loaded.added_tokens.len(), 26);

    let added = AddedTokens::new(&loaded.added_tokens);
    let encoder = Bpe::new(&loaded.model.vocab, &loaded.model.merges);
    let mut cache = PieceCache::new();
    let decoder = Decoder::new(&loaded.model.vocab, &loaded.added_tokens);

    for (text, expected) in CASES {
        let ids = encode(&added, &encoder, &mut cache, text);
        assert_eq!(&ids, expected, "{text:?}");
        for skip_special in [false, true] {
            let want = expected_text(text, skip_special, &loaded.added_tokens);
            assert_eq!(
                decoder.decode(&ids, skip_special),
                want,
                "decode {text:?} skip_special={skip_special}"
            );
        }
    }

    assert_eq!(decoder.decode(&[9707], false), "Hello");
    assert_eq!(decoder.decode(&[90316], false), " 😀");
    assert_eq!(decoder.decode(&[151645], false), "<|im_end|>");
    assert_eq!(decoder.decode(&[151645], true), "");
    assert_eq!(decoder.decode(&[151667], true), "<think>");
    assert_eq!(decoder.decode(&[151669], false), "");

    let grinning = [172u32, 253, 246, 222];
    assert_eq!(decoder.decode(&grinning, false), "😀");
    assert_eq!(decoder.decode(&[172], false), "\u{FFFD}");
}

#[test]
fn chat_template_matches_qwen3() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/tokenizer.json");
    let loaded = load(&path).expect("load tokenizer");
    let added = AddedTokens::new(&loaded.added_tokens);
    let encoder = Bpe::new(&loaded.model.vocab, &loaded.model.merges);
    let chat = ChatTemplate::new();
    let assert_chat = |messages: &[Message],
                       add_generation_prompt: bool,
                       enable_thinking: bool,
                       prompt: &str,
                       ids: &[u32]| {
        let rendered = chat
            .apply_chat_template(messages, add_generation_prompt, enable_thinking)
            .expect("chat template");
        assert_eq!(rendered, prompt);
        let encoded = encode(&added, &encoder, &mut PieceCache::new(), &rendered);
        assert_eq!(encoded, ids, "{prompt:?}");
    };

    assert_chat(
        &[msg(Role::User, "Hi!")],
        true,
        true,
        "<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n",
        &[151644, 872, 198, 13048, 0, 151645, 198, 151644, 77091, 198],
    );
    assert_chat(
        &[
            msg(Role::System, "You are helpful."),
            msg(Role::User, "Hi!"),
        ],
        true,
        true,
        "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n",
        &[
            151644, 8948, 198, 2610, 525, 10950, 13, 151645, 198, 151644, 872, 198, 13048, 0,
            151645, 198, 151644, 77091, 198,
        ],
    );
    assert_chat(
        &[
            msg(Role::User, "What is 2+2?"),
            msg(Role::Assistant, "<think>\nAdd the numbers.\n</think>\n\n4"),
            msg(Role::User, "Show your work."),
            msg(Role::Assistant, "<think>\nnew\n</think>\n\n6"),
        ],
        true,
        true,
        "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>\n<|im_start|>user\nShow your work.<|im_end|>\n<|im_start|>assistant\n<think>\nnew\n</think>\n\n6<|im_end|>\n<|im_start|>assistant\n",
        &[
            151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198, 19,
            151645, 198, 151644, 872, 198, 7812, 697, 975, 13, 151645, 198, 151644, 77091, 198,
            151667, 198, 931, 198, 151668, 271, 21, 151645, 198, 151644, 77091, 198,
        ],
    );
    assert_chat(
        &[msg(Role::User, "Hi!")],
        true,
        false,
        "<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        &[
            151644, 872, 198, 13048, 0, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271,
        ],
    );
    assert_chat(
        &[
            msg(Role::User, "Weather?"),
            msg(Role::Assistant, "I will check."),
            msg(Role::Tool, "sunny"),
        ],
        true,
        true,
        "<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\nI will check.<|im_end|>\n<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n<|im_start|>assistant\n",
        &[
            151644, 872, 198, 28981, 30, 151645, 198, 151644, 77091, 198, 40, 686, 1779, 13, 151645,
            198, 151644, 872, 198, 151665, 198, 82, 27297, 198, 151666, 151645, 198, 151644, 77091,
            198,
        ],
    );
}

fn msg(role: Role, content: &str) -> Message {
    Message {
        role,
        content: content.to_string(),
    }
}

#[test]
fn long_pieces_round_trip() {
    let loaded = load_tokenizer();
    let added = AddedTokens::new(&loaded.added_tokens);
    let encoder = Bpe::new(&loaded.model.vocab, &loaded.model.merges);
    let mut cache = PieceCache::new();
    let decoder = Decoder::new(&loaded.model.vocab, &loaded.added_tokens);

    for text in [" ".repeat(10_000), "A".repeat(10_000)] {
        let ids = encode(&added, &encoder, &mut cache, &text);
        assert_eq!(decoder.decode(&ids, false), text);
    }

    let blob = base64_blob(8_192);
    let ids = encode(&added, &encoder, &mut cache, &blob);
    assert_eq!(decoder.decode(&ids, false), blob);
}

fn load_tokenizer() -> Tokenizer {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/tokenizer.json");
    load(&path).expect("load tokenizer")
}

fn base64_blob(n: usize) -> String {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=";
    alphabet
        .iter()
        .cycle()
        .take(n)
        .map(|byte| *byte as char)
        .collect()
}

fn expected_text(text: &str, skip_special: bool, added: &[AddedToken]) -> String {
    let text = if text == "cafe\u{0301}" {
        "café".to_string()
    } else {
        text.to_string()
    };
    if !skip_special {
        return text;
    }
    let mut stripped = text;
    for token in added {
        if token.special {
            stripped = stripped.replace(&token.content, "");
        }
    }
    stripped
}
