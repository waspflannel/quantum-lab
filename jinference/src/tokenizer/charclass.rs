use std::cmp::Ordering;
use std::sync::OnceLock;

use regex_syntax::hir::{Class, HirKind};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Letter,
    Number,
    Newline,
    Space,
    Other,
}

struct Tables {
    ascii: [Kind; 128],
    ranges: Vec<(char, char, Kind)>,
    folds: Vec<(char, u8)>,
}

pub fn kind(c: char) -> Kind {
    let tables = tables();
    if c.is_ascii() {
        return tables.ascii[c as usize];
    }
    range_kind(&tables.ranges, c)
}

pub fn folds_to(c: char, letter: u8) -> bool {
    tables().folds.contains(&(c, letter))
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

fn build_tables() -> Tables {
    let ranges = kind_ranges();
    let mut ascii = [Kind::Other; 128];
    for byte in 0..128u8 {
        ascii[byte as usize] = range_kind(&ranges, char::from(byte));
    }
    Tables {
        ascii,
        ranges,
        folds: case_folds(),
    }
}

fn kind_ranges() -> Vec<(char, char, Kind)> {
    let mut ranges = Vec::new();
    for (pattern, kind) in [
        (r"\p{L}", Kind::Letter),
        (r"\p{N}", Kind::Number),
        (r"[\r\n]", Kind::Newline),
        (r"[\s&&[^\r\n]]", Kind::Space),
    ] {
        for (start, end) in class_ranges(pattern) {
            ranges.push((start, end, kind));
        }
    }
    ranges.sort_by_key(|range| range.0);
    ranges
}

fn case_folds() -> Vec<(char, u8)> {
    let mut folds = Vec::new();
    for letter in b'a'..=b'z' {
        for (start, end) in class_ranges(&format!("(?i){}", char::from(letter))) {
            for c in start..=end {
                folds.push((c, letter));
            }
        }
    }
    folds
}

fn class_ranges(pattern: &str) -> Vec<(char, char)> {
    let hir = regex_syntax::parse(pattern).expect("unicode class pattern");
    match hir.kind() {
        HirKind::Class(Class::Unicode(class)) => class
            .ranges()
            .iter()
            .map(|range| (range.start(), range.end()))
            .collect(),
        _ => panic!("{pattern} is not a unicode class"),
    }
}

fn range_kind(ranges: &[(char, char, Kind)], c: char) -> Kind {
    let found = ranges.binary_search_by(|&(start, end, _)| {
        if end < c {
            Ordering::Less
        } else if start > c {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    match found {
        Ok(index) => ranges[index].2,
        Err(_) => Kind::Other,
    }
}
