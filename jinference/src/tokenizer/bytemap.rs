use std::collections::HashMap;
use std::sync::OnceLock;

fn is_identity_byte(byte: u8) -> bool {
    matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

pub fn byte_to_char(byte: u8) -> char {
    if is_identity_byte(byte) {
        return byte as char;
    }
    let n = (0..byte).filter(|&b| !is_identity_byte(b)).count() as u32;
    char::from_u32(0x100 + n).expect("0x100 + n is below the surrogates")
}

fn unicode_to_byte() -> &'static HashMap<char, u8> {
    static MAP: OnceLock<HashMap<char, u8>> = OnceLock::new();
    MAP.get_or_init(|| (0..=255).map(|byte| (byte_to_char(byte), byte)).collect())
}

pub fn token_str_to_bytes(token: &str) -> Vec<u8> {
    let map = unicode_to_byte();
    token.chars().map(|ch| map[&ch]).collect()
}
