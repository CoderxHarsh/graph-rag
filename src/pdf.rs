//! PDF to clean text, one string per page.
//!
//! A PDF stores positioned glyphs, not paragraphs, so the raw text needs repair before
//! the sentence-aware chunker can use it:
//!   1. characters: expand ligatures, drop control and private-use (unmapped font) glyphs,
//!   2. drop headers, footers and page numbers, which repeat on every page and would
//!      otherwise end up inside chunks and entities,
//!   3. join letter-spaced words ("c h u n k"),
//!   4. re-join wrapped lines and words hyphenated across lines.
//!
//! Only the text layer is read. Scanned pages have none and come back empty (no OCR).

use anyhow::{Result, anyhow};
use std::collections::{HashMap, HashSet};

/// Lines at the top and bottom of a page that are checked for repeated headers/footers.
const EDGE_LINES: usize = 2;

/// Extract and clean the text of every page. CPU-bound: call from a blocking thread.
/// The parser may panic on malformed files, so callers must also handle that.
pub fn extract_pages(bytes: &[u8]) -> Result<Vec<String>> {
    let raw = pdf_extract::extract_text_from_mem_by_pages(bytes).map_err(|e| anyhow!("{e}"))?;
    Ok(clean_pages(&raw))
}

fn clean_pages(raw: &[String]) -> Vec<String> {
    let mut pages: Vec<Vec<String>> = raw.iter().map(|p| clean_chars(p).lines().map(tidy).collect()).collect();
    strip_headers_and_footers(&mut pages);
    pages.iter().map(|lines| reflow(lines)).collect()
}

fn clean_chars(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\u{fb00}' => out.push_str("ff"),
            '\u{fb01}' => out.push_str("fi"),
            '\u{fb02}' => out.push_str("fl"),
            '\u{fb03}' => out.push_str("ffi"),
            '\u{fb04}' => out.push_str("ffl"),
            '\u{ad}' => {} // soft hyphen
            '\n' => out.push('\n'),
            '\u{e000}'..='\u{f8ff}' => out.push(' '),
            c if c.is_control() || c.is_whitespace() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn tidy(line: &str) -> String {
    join_spaced_letters(line).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Letter-spaced text comes out as "c h u n k _ i d", with wider gaps between words. Join
/// runs of at least `MIN_SPACED` single characters; nothing would match them otherwise.
fn join_spaced_letters(line: &str) -> String {
    const MIN_SPACED: usize = 4;
    let tokens: Vec<&str> = line.split(' ').collect();
    let single = |t: &&str| t.chars().count() == 1;
    let runs = tokens.chunk_by(|a, b| single(a) && single(b));
    runs.map(|run| run.join(if run.len() >= MIN_SPACED { "" } else { " " })).collect::<Vec<_>>().join(" ")
}

/// "Guide - page 12" and "Guide - page 13" are the same footer.
fn line_key(line: &str) -> String {
    let mut out = String::new();
    for c in line.to_lowercase().chars() {
        if !c.is_ascii_digit() {
            out.push(c);
        } else if !out.ends_with('#') {
            out.push('#');
        }
    }
    out
}

fn edge_lines(lines: &[String]) -> HashSet<usize> {
    let filled: Vec<usize> = (0..lines.len()).filter(|i| !lines[*i].is_empty()).collect();
    filled.iter().take(EDGE_LINES).chain(filled.iter().rev().take(EDGE_LINES)).copied().collect()
}

/// Remove edge lines that repeat on at least half of the pages (and at least 3), and bare page numbers.
fn strip_headers_and_footers(pages: &mut [Vec<String>]) {
    let mut seen: HashMap<String, usize> = HashMap::new();
    for lines in pages.iter() {
        let keys: HashSet<String> = edge_lines(lines).into_iter().map(|i| line_key(&lines[i])).collect();
        for k in keys {
            *seen.entry(k).or_default() += 1;
        }
    }
    let min = pages.len().div_ceil(2).max(3);
    for lines in pages {
        for i in edge_lines(lines) {
            let key = line_key(&lines[i]);
            if key == "#" || seen[&key] >= min {
                lines[i].clear();
            }
        }
    }
}

fn is_list_item(line: &str) -> bool {
    let first = line.split(' ').next().unwrap_or("");
    let numbered =
        first.strip_suffix(['.', ')']).is_some_and(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
    numbered || matches!(first, "-" | "*" | "\u{2022}" | "\u{25aa}" | "\u{25b8}" | "\u{2013}")
}

/// Join wrapped lines into paragraphs separated by a blank line.
fn reflow(lines: &[String]) -> String {
    let mut out = String::new();
    let mut blank = false;
    for line in lines {
        if line.is_empty() {
            blank = true;
            continue;
        }
        let continues = line.starts_with(char::is_lowercase);
        let open = !out.ends_with(['.', '!', '?', ':']);
        if out.is_empty() {
        } else if continues && out.ends_with('-') && out.chars().rev().nth(1).is_some_and(char::is_alphabetic) {
            out.pop();
        } else if is_list_item(line) || (blank && !(continues && open)) {
            out.push_str("\n\n");
        } else {
            out.push(' ');
        }
        out.push_str(line);
        blank = false;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clean(pages: &[&str]) -> Vec<String> {
        clean_pages(&pages.iter().map(|p| p.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn wrapped_and_hyphenated_lines_are_joined() {
        let p = clean(&["The robot needs main-\ntenance every\nsix months.\n\nNew paragraph."]);
        assert_eq!(p[0], "The robot needs maintenance every six months.\n\nNew paragraph.");
    }

    #[test]
    fn a_sentence_split_by_a_blank_line_is_joined() {
        assert_eq!(clean(&["Open the cover,\n\nthen press reset."])[0], "Open the cover, then press reset.");
    }

    #[test]
    fn repeated_headers_footers_and_page_numbers_are_removed() {
        let p = clean(&[
            "Atlas Manual\nAtlas lifts 25 kg.\nConfidential 1",
            "Atlas Manual\nIt runs for 8 hours.\nConfidential 2",
            "Atlas Manual\nIt costs 900 euros.\nConfidential 3",
            "Atlas Manual\nIt ships in May.\n4",
        ]);
        assert_eq!(p, vec!["Atlas lifts 25 kg.", "It runs for 8 hours.", "It costs 900 euros.", "It ships in May."]);
    }

    #[test]
    fn ligatures_and_unmapped_glyphs() {
        assert_eq!(clean(&["\u{e072}\u{e094} The \u{fb01}rst o\u{fb03}ce"])[0], "The first office");
    }

    #[test]
    fn letter_spaced_words_are_joined() {
        assert_eq!(clean(&["Why store c h u n k _ i d on it?"])[0], "Why store chunk_id on it?");
        assert_eq!(clean(&["in g r a p h   d a t a b a s e now"])[0], "in graph database now");
        assert_eq!(clean(&["Plan A or B is fine"])[0], "Plan A or B is fine");
    }

    #[test]
    fn list_items_stay_separate() {
        assert_eq!(clean(&["Parts:\n\u{2022} arm\n\u{2022} base"])[0], "Parts:\n\n\u{2022} arm\n\n\u{2022} base");
    }

    #[test]
    fn real_file_is_extracted_page_by_page() {
        let p = extract_pages(include_bytes!("../tests/fixtures/manual.pdf")).unwrap();
        assert_eq!(p.len(), 3);
        assert!(p[1].contains("The Zephyr drone needs maintenance every 90 days."), "{p:?}");
        assert!(p.iter().all(|t| !t.contains("Zephyr Manual")), "{p:?}");
    }

    #[test]
    fn not_a_pdf_is_an_error() {
        assert!(extract_pages(b"hello").is_err());
    }
}
