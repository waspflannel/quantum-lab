use aho_corasick::{AhoCorasick, MatchKind};
use serde::Deserialize;
use smallvec::{smallvec, SmallVec};

#[derive(Deserialize)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
}

pub enum Segment<'a> {
    Text(&'a str),
    Added(u32),
}

pub type Segments<'a> = SmallVec<[Segment<'a>; 4]>;

pub struct AddedTokens {
    matcher: AhoCorasick,
    ids: Vec<u32>,
}

impl AddedTokens {
    pub fn new(tokens: &[AddedToken]) -> Self {
        let matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(tokens.iter().map(|token| token.content.as_str()))
            .expect("added tokens build a matcher");
        let ids = tokens.iter().map(|token| token.id).collect();
        Self { matcher, ids }
    }

    pub fn split<'a>(&self, text: &'a str) -> Segments<'a> {
        if !text.contains('<') {
            one_text_segment(text)
        } else {
            self.scan(text)
        }
    }

    fn scan<'a>(&self, text: &'a str) -> Segments<'a> {
        let mut segments = SmallVec::new();
        let mut covered_to = 0;
        for found in self.matcher.find_iter(text) {
            if found.start() > covered_to {
                segments.push(Segment::Text(&text[covered_to..found.start()]));
            }
            segments.push(Segment::Added(self.ids[found.pattern().as_usize()]));
            covered_to = found.end();
        }
        if covered_to < text.len() {
            segments.push(Segment::Text(&text[covered_to..]));
        }
        segments
    }
}

fn one_text_segment(text: &str) -> Segments<'_> {
    if text.is_empty() {
        SmallVec::new()
    } else {
        smallvec![Segment::Text(text)]
    }
}
