use super::charclass::{folds_to, kind, Kind};

const CONTRACTION_TAILS: [&str; 7] = ["s", "t", "re", "ve", "m", "ll", "d"];

pub fn pieces(text: &str) -> impl Iterator<Item = &str> {
    let mut start = 0;
    std::iter::from_fn(move || {
        if start == text.len() {
            return None;
        }
        let end = piece_end(text, start);
        let piece = &text[start..end];
        start = end;
        Some(piece)
    })
}

fn piece_end(text: &str, start: usize) -> usize {
    if let Some(end) = contraction_end(text, start) {
        return end;
    }
    if let Some(end) = letter_run_end(text, start) {
        return end;
    }
    if let Some(end) = number_end(text, start) {
        return end;
    }
    if let Some(end) = punctuation_end(text, start) {
        return end;
    }
    if let Some(end) = whitespace_with_newline_end(text, start) {
        return end;
    }
    whitespace_end(text, start)
}

fn contraction_end(text: &str, start: usize) -> Option<usize> {
    if !text[start..].starts_with('\'') {
        return None;
    }
    for tail in CONTRACTION_TAILS {
        if let Some(end) = folded_tail_end(text, start + 1, tail) {
            return Some(end);
        }
    }
    None
}

fn folded_tail_end(text: &str, start: usize, tail: &str) -> Option<usize> {
    let mut at = start;
    for letter in tail.bytes() {
        let (c, after) = char_at(text, at)?;
        if !folds_to(c, letter) {
            return None;
        }
        at = after;
    }
    Some(at)
}

fn letter_run_end(text: &str, start: usize) -> Option<usize> {
    let (first, after_first) = kind_at(text, start)?;
    let letters_from = match first {
        Kind::Letter => start,
        Kind::Space | Kind::Other => after_first,
        Kind::Number | Kind::Newline => return None,
    };
    let end = run_end(text, letters_from, Kind::Letter);
    (end > letters_from).then_some(end)
}

fn number_end(text: &str, start: usize) -> Option<usize> {
    match kind_at(text, start)? {
        (Kind::Number, after) => Some(after),
        _ => None,
    }
}

fn punctuation_end(text: &str, start: usize) -> Option<usize> {
    let others_from = if text[start..].starts_with(' ') {
        start + 1
    } else {
        start
    };
    let others_end = run_end(text, others_from, Kind::Other);
    if others_end == others_from {
        return None;
    }
    Some(run_end(text, others_end, Kind::Newline))
}

fn whitespace_with_newline_end(text: &str, start: usize) -> Option<usize> {
    let mut at = start;
    let mut after_last_newline = None;
    while let Some((kind, after)) = kind_at(text, at) {
        match kind {
            Kind::Newline => after_last_newline = Some(after),
            Kind::Space => {}
            _ => break,
        }
        at = after;
    }
    after_last_newline
}

fn whitespace_end(text: &str, start: usize) -> usize {
    let mut at = start;
    let mut last_space = start;
    while let Some((Kind::Space, after)) = kind_at(text, at) {
        last_space = at;
        at = after;
    }
    let followed_by_text = at < text.len();
    if followed_by_text && last_space > start {
        last_space
    } else {
        at
    }
}

fn run_end(text: &str, start: usize, wanted: Kind) -> usize {
    let mut at = start;
    while let Some((found, after)) = kind_at(text, at) {
        if found != wanted {
            break;
        }
        at = after;
    }
    at
}

fn kind_at(text: &str, at: usize) -> Option<(Kind, usize)> {
    let &byte = text.as_bytes().get(at)?;
    if byte.is_ascii() {
        return Some((kind(char::from(byte)), at + 1));
    }
    let (c, after) = char_at(text, at)?;
    Some((kind(c), after))
}

fn char_at(text: &str, at: usize) -> Option<(char, usize)> {
    let c = text[at..].chars().next()?;
    Some((c, at + c.len_utf8()))
}
