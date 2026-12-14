//! Sentence-aware chunking with overlap.
//!
//! Text is split into sentences, then sentences are packed into chunks of at most
//! `size` characters. Each new chunk starts with the tail of the previous one
//! (up to `overlap` chars, snapped to sentence boundaries) so facts that straddle
//! a boundary stay retrievable. A sentence is only cut if it alone exceeds `size`.

#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub index: usize,
    pub text: String,
    /// first and last page the text comes from (1-based), for paged documents
    pub pages: Option<(usize, usize)>,
}

/// Marks a page start while paged text is split. A private-use character, which `pdf` removes from its input.
const PAGE_BREAK: char = '\u{e000}';

/// Words after which a period does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "inc", "ltd", "co", "corp", "fig",
    "approx", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
];

/// True if `cur` (ending in '.') ends with an abbreviation or a single-letter initial ("J.").
fn ends_with_abbreviation(cur: &str) -> bool {
    let word = cur.trim_end_matches('.').rsplit(|c: char| c.is_whitespace() || c == '(').next().unwrap_or("");
    let w = word.to_lowercase();
    ABBREVIATIONS.contains(&w.as_str()) || (word.chars().count() == 1 && word.chars().all(char::is_uppercase))
}

pub(crate) fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for para in text.split("\n\n") {
        let chars: Vec<char> = para.trim().chars().collect();
        let mut cur = String::new();
        for (i, &c) in chars.iter().enumerate() {
            cur.push(c);
            let ends = matches!(c, '.' | '!' | '?' | '\n');
            let next_is_space = chars.get(i + 1).is_none_or(|n| n.is_whitespace());
            if ends && next_is_space && !(c == '.' && ends_with_abbreviation(&cur)) {
                let s = cur.trim();
                if !s.is_empty() {
                    out.push(s.to_string());
                }
                cur.clear();
            }
        }
        let s = cur.trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
    out
}

/// Hard-split a sentence that alone exceeds `size`, on whitespace.
fn split_long(sentence: &str, size: usize) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    for word in sentence.split_whitespace() {
        if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > size {
            parts.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(word);
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

pub fn chunk_text(text: &str, size: usize, overlap: usize) -> Vec<Chunk> {
    let mut chunks = chunk_pages(&[text], size, overlap);
    for c in &mut chunks {
        c.pages = None;
    }
    chunks
}

/// Chunk a paged document as one text, so facts that run over a page end stay together,
/// while keeping track of the pages each chunk comes from.
pub fn chunk_pages<S: AsRef<str>>(pages: &[S], size: usize, overlap: usize) -> Vec<Chunk> {
    let text = pages.iter().map(AsRef::as_ref).collect::<Vec<_>>().join(&format!(" {PAGE_BREAK} "));
    let mut page = 1;
    let size = size.max(50);
    let overlap = overlap.min(size / 2);

    let sentences = split_sentences(&text)
        .into_iter()
        .flat_map(|s| if s.chars().count() > size { split_long(&s, size) } else { vec![s] })
        .filter_map(|s| {
            if !s.contains(PAGE_BREAK) {
                return Some((s, page, page));
            }
            let start = page
                + s.chars().take_while(|c| *c == PAGE_BREAK || c.is_whitespace()).filter(|c| *c == PAGE_BREAK).count();
            page += s.matches(PAGE_BREAK).count();
            let text = s.replace(PAGE_BREAK, " ").split_whitespace().collect::<Vec<_>>().join(" ");
            // the sentence ends before any trailing page breaks
            let end = page
                - s.chars()
                    .rev()
                    .take_while(|c| *c == PAGE_BREAK || c.is_whitespace())
                    .filter(|c| *c == PAGE_BREAK)
                    .count();
            (!text.is_empty()).then_some((text, start, end))
        });

    let chunk = |index: usize, window: &[(String, usize, usize)]| Chunk {
        index,
        text: window.iter().map(|(s, ..)| s.as_str()).collect::<Vec<_>>().join(" "),
        pages: window.first().zip(window.last()).map(|(a, b)| (a.1, b.2)),
    };

    let mut chunks: Vec<Chunk> = Vec::new();
    let mut window: Vec<(String, usize, usize)> = Vec::new();
    let mut len = 0usize;
    // sentences at the front of `window` that are only carried-over overlap
    let mut carried = 0usize;

    for s in sentences {
        let sl = s.0.chars().count();
        if !window.is_empty() && len + 1 + sl > size {
            chunks.push(chunk(chunks.len(), &window));
            let mut keep: Vec<(String, usize, usize)> = Vec::new();
            let mut kept = 0;
            for prev in window.iter().rev() {
                let pl = prev.0.chars().count();
                if kept + pl > overlap || kept + pl + 1 + sl > size {
                    break;
                }
                kept += pl + 1;
                keep.push(prev.clone());
            }
            keep.reverse();
            carried = keep.len();
            len = kept;
            window = keep;
        }
        len += sl + 1;
        window.push(s);
    }
    if window.len() > carried {
        chunks.push(chunk(chunks.len(), &window));
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_text_gives_no_chunks() {
        assert!(chunk_text("  \n\n ", 200, 50).is_empty());
    }

    #[test]
    fn short_text_is_one_chunk() {
        let c = chunk_text("Hello world. Second sentence.", 200, 50);
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].text, "Hello world. Second sentence.");
    }

    #[test]
    fn chunks_respect_size_and_overlap() {
        let text = (1..=30).map(|i| format!("This is sentence number {i}.")).collect::<Vec<_>>().join(" ");
        let chunks = chunk_text(&text, 120, 40);
        assert!(chunks.len() > 2);
        for c in &chunks {
            assert!(c.text.chars().count() <= 120, "too long: {}", c.text);
        }
        // consecutive chunks share their boundary sentence
        let last_sentence = chunks[0].text.rsplit(". ").next().unwrap();
        assert!(chunks[1].text.contains(last_sentence));
        // every sentence survives somewhere
        for i in 1..=30 {
            assert!(chunks.iter().any(|c| c.text.contains(&format!("number {i}."))));
        }
    }

    #[test]
    fn paged_chunks_know_their_pages() {
        let pages = [
            "First page fact one. A sentence that runs",
            "over the page end. Second page fact.",
            "",
            "Fourth page fact.",
        ];
        let one = chunk_pages(&pages, 500, 0);
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].pages, Some((1, 4)));
        assert!(one[0].text.contains("A sentence that runs over the page end."), "{}", one[0].text);

        let small = chunk_pages(&pages, 50, 0);
        let find = |t: &str| small.iter().find(|c| c.text.contains(t)).unwrap().pages;
        assert_eq!(find("runs over the page end."), Some((1, 2)));
        assert_eq!(find("Fourth page fact."), Some((2, 4)), "{small:?}");
        assert_eq!(chunk_text("Plain text.", 200, 0)[0].pages, None);
    }

    #[test]
    fn abbreviations_and_initials_do_not_end_sentences() {
        let s = split_sentences("Dr. Smith met J. K. Rowling in 2001. They talked, e.g. about books. Done.");
        assert_eq!(s, vec!["Dr. Smith met J. K. Rowling in 2001.", "They talked, e.g. about books.", "Done."]);
    }

    #[test]
    fn decimals_do_not_end_sentences() {
        assert_eq!(split_sentences("It runs HeliosOS 3.2 today. Next."), vec!["It runs HeliosOS 3.2 today.", "Next."]);
    }

    #[test]
    fn oversized_sentence_is_split() {
        let long = "word ".repeat(200);
        let chunks = chunk_text(&long, 100, 20);
        assert!(chunks.len() > 1);
        assert!(chunks.iter().all(|c| c.text.chars().count() <= 100));
    }
}
