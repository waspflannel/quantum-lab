use std::borrow::Cow;

use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};

pub fn nfc(text: &str) -> Cow<'_, str> {
    if text.is_ascii() || is_text_already_normalized(text) {
        Cow::Borrowed(text)
    } else {
        normalize_text(text)
    }
}

fn is_text_already_normalized(text: &str) -> bool {
    is_nfc_quick(text.chars()) == IsNormalized::Yes
}

fn normalize_text(text: &str) -> Cow<'_, str> {
    Cow::Owned(text.nfc().collect())
}
