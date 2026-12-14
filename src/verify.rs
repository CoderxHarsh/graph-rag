//! Claim-level verification of generated answers.
//!
//! The answer is split into sentences and every sentence must be supported by the
//! passage(s) it cites:
//!   - every number in the sentence appears in those passages, in a sentence that is
//!     about the same thing (shares a content word with the claim or the question), and
//!   - at least `MIN_OVERLAP` of its content words do (light stemming).
//!
//! Citation numbers that don't exist are removed. A sentence without a citation
//! inherits the next citation in its paragraph ("A. B [2]." cites [2] for both); if
//! the cited passage does not support it, the passage that does is found and cited
//! instead (small models often answer correctly but forget or misplace `[n]`).
//! Sentences no passage supports are dropped and reported. If nothing supported is
//! left, the answer becomes the refusal.
//!
//! Statements of absence ("the documents do not say ...") need no word overlap,
//! but any numbers in them must still be supported.

use crate::{chunker::split_sentences, rerank::tokenize};
use std::collections::HashSet;

pub const REFUSAL: &str = "I don't know based on the provided documents.";
const MIN_OVERLAP: f64 = 0.5;

/// Units and month names travel with numbers of any fact ("12 months" of warranty, of a
/// lease), so sharing one does not show that two sentences are about the same thing.
const UNITS: &[&str] = &[
    "second",
    "seconds",
    "minute",
    "minutes",
    "hour",
    "hours",
    "day",
    "days",
    "week",
    "weeks",
    "month",
    "months",
    "year",
    "years",
    "kg",
    "km",
    "cm",
    "mm",
    "meter",
    "meters",
    "metres",
    "euro",
    "euros",
    "dollar",
    "dollars",
    "usd",
    "eur",
    "percent",
    "hundred",
    "thousand",
    "million",
    "billion",
    "january",
    "february",
    "march",
    "april",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
];

/// Sentences starting with one of these take their subject from the sentence before.
const PRONOUNS: &[&str] =
    &["it", "its", "they", "their", "he", "his", "she", "her", "this", "that", "these", "those", "both"];

#[derive(Debug, Clone, PartialEq)]
pub struct Verification {
    pub answer: String,
    pub refused: bool,
    /// sentences removed because no passage supports them
    pub unsupported: Vec<String>,
    /// sentences whose citation was added or corrected by attribution
    pub repaired: usize,
    /// distinct passage numbers cited in the final answer
    pub cited: Vec<usize>,
}

impl Verification {
    pub fn refusal(unsupported: Vec<String>) -> Self {
        Self { answer: REFUSAL.into(), refused: true, unsupported, repaired: 0, cited: vec![] }
    }
}

/// A sentence of the answer with its citations pulled out.
#[derive(Debug, Clone)]
pub struct Claim {
    pub text: String,
    pub cites: Vec<usize>,
    /// whitespace that followed the sentence in the original ("\n" keeps list layout)
    pub sep: String,
    pub absence: bool,
}

pub fn is_refusal(text: &str) -> bool {
    let t = text.trim().to_lowercase().replace('\u{2019}', "'");
    t.starts_with("i don't know") || t.starts_with("i do not know") || t.contains("i don't know based on the provided")
}

fn is_absence(text: &str) -> bool {
    const MARKERS: &[&str] = &[
        "not mention",
        "not specif",
        "no information",
        "not provided",
        "not stated",
        "not state",
        "not explicitly",
        "not say",
        "not contain",
        "not include",
        "does not indicate",
        "is missing",
        "unclear",
        "not available",
        "no mention",
        "not given",
        "not known",
    ];
    let t = text.to_lowercase().replace("n't", " not");
    MARKERS.iter().any(|m| t.contains(m))
}

/// Split an answer into sentences, extracting `[n]` markers (`[1][2]` and `[1, 2]`).
pub fn claims(answer: &str) -> Vec<Claim> {
    // 1. sentence segmentation; a sentence ends at . ! ? followed by whitespace, or a newline
    let chars: Vec<char> = answer.chars().collect();
    let mut segs: Vec<(String, String)> = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' {
            segs.push((std::mem::take(&mut cur), "\n".into()));
            i += 1;
            continue;
        }
        cur.push(c);
        let next_ws = chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        let prev_digit = i > 0 && chars[i - 1].is_ascii_digit();
        let next_digit = chars.get(i + 1).is_some_and(|n| n.is_ascii_digit());
        if matches!(c, '.' | '!' | '?') && next_ws && !(prev_digit && next_digit) {
            segs.push((std::mem::take(&mut cur), " ".into()));
        }
        i += 1;
    }
    segs.push((cur, String::new()));

    // 2. extract citations; markers at the start of a segment belong to the previous sentence
    let mut out: Vec<Claim> = Vec::new();
    for (seg, sep) in segs {
        let (lead, rest) = split_leading_citations(&seg);
        if !lead.is_empty()
            && let Some(prev) = out.last_mut()
        {
            prev.cites.extend(lead);
        }
        let (text, cites) = strip_citations(rest);
        let text = text.trim().to_string();
        if text.is_empty() || text.chars().all(|c| !c.is_alphanumeric()) {
            if let Some(prev) = out.last_mut() {
                prev.cites.extend(cites);
                if sep == "\n" {
                    prev.sep = sep;
                }
            }
            continue;
        }
        let absence = is_absence(&text);
        out.push(Claim { text, cites, sep, absence });
    }
    for c in &mut out {
        let mut seen = HashSet::new();
        c.cites.retain(|n| seen.insert(*n));
    }
    out
}

fn parse_marker(inner: &str) -> Option<Vec<usize>> {
    let nums: Vec<usize> = inner
        .split([',', ';'])
        .map(|p| p.trim().trim_start_matches(['#', 'n']).trim().parse::<usize>().ok())
        .collect::<Option<_>>()?;
    (!nums.is_empty()).then_some(nums)
}

fn split_leading_citations(seg: &str) -> (Vec<usize>, &str) {
    let mut cites = Vec::new();
    let mut rest = seg.trim_start();
    while let Some(r) = rest.strip_prefix('[') {
        let Some(end) = r.find(']') else { break };
        let Some(nums) = parse_marker(&r[..end]) else { break };
        cites.extend(nums);
        rest = r[end + 1..].trim_start_matches([' ', ',', '.']);
    }
    (cites, rest)
}

/// Remove `[n]` markers from a sentence, returning the clean text and the numbers.
fn strip_citations(s: &str) -> (String, Vec<usize>) {
    let mut out = String::with_capacity(s.len());
    let mut cites = Vec::new();
    let mut rest = s;
    while let Some(start) = rest.find('[') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        match after.find(']').and_then(|end| parse_marker(&after[..end]).map(|n| (end, n))) {
            Some((end, nums)) => {
                cites.extend(nums);
                rest = &after[end + 1..];
            }
            None => {
                out.push('[');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    // "fact ." -> "fact."
    let mut clean = out.split_whitespace().collect::<Vec<_>>().join(" ");
    for p in [" .", " ,", " ;", " !", " ?"] {
        clean = clean.replace(p, &p[1..]);
    }
    (clean, cites)
}

fn numbers(s: &str) -> HashSet<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = HashSet::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let mut n = String::new();
            while i < chars.len() {
                let c = chars[i];
                let joins =
                    (c == '.' || c == ',') && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit()) && !n.is_empty();
                if c.is_ascii_digit() {
                    n.push(c);
                } else if joins {
                    if c == '.' {
                        n.push('.');
                    } // "1,200" -> "1200"
                } else {
                    break;
                }
                i += 1;
            }
            out.insert(n);
        } else {
            i += 1;
        }
    }
    out
}

fn stem(w: &str) -> String {
    w.chars().take(5).collect()
}

/// Every number of the claim appears in an evidence sentence that shares a content word
/// with the claim or the question, so "he left in 2022" cannot support "HeliosOS was released in 2022".
/// A sentence that starts with a pronoun also counts the words of the one before it.
fn numbers_anchored(question: &str, claim: &str, evidence: &str) -> bool {
    let mut missing = numbers(claim);
    if missing.is_empty() {
        return true;
    }
    let words = |s: &str| -> HashSet<String> {
        let is_word = |t: &String| !t.starts_with(|c: char| c.is_ascii_digit()) && !UNITS.contains(&t.as_str());
        tokenize(s).iter().filter(|t| is_word(t)).map(|t| stem(t)).collect()
    };
    let mut anchors = words(claim);
    // a claim of only numbers and units ("12 months.") has nothing to anchor to
    let bare = anchors.is_empty();
    // short answers leave their subject to the question ("The overlap is 150 characters.")
    anchors.extend(words(question));
    let mut context: HashSet<String> = HashSet::new();
    for sentence in split_sentences(evidence) {
        let first = sentence.split(|c: char| !c.is_alphanumeric()).find(|w| !w.is_empty()).unwrap_or("");
        let mut here = words(&sentence);
        if PRONOUNS.contains(&first.to_lowercase().as_str()) {
            here.extend(context);
        }
        if bare || !anchors.is_disjoint(&here) {
            let found = numbers(&sentence);
            missing.retain(|n| !found.contains(n));
        }
        context = here;
    }
    missing.is_empty()
}

/// Support of one claim by an evidence text: (numbers all present, content overlap).
fn support(claim: &str, evidence: &str) -> (bool, f64) {
    let ev_nums = numbers(evidence);
    let nums_ok = numbers(claim).iter().all(|n| ev_nums.contains(n));
    let ev: HashSet<String> = tokenize(evidence).iter().map(|t| stem(t)).collect();
    let toks: HashSet<String> =
        tokenize(claim).iter().filter(|t| !t.chars().all(|c| c.is_ascii_digit())).map(|t| stem(t)).collect();
    let overlap =
        if toks.is_empty() { 1.0 } else { toks.iter().filter(|t| ev.contains(*t)).count() as f64 / toks.len() as f64 };
    (nums_ok, overlap)
}

fn supported(question: &str, claim: &Claim, evidence: &str) -> bool {
    let (nums_ok, overlap) = support(&claim.text, evidence);
    nums_ok && (claim.absence || (overlap >= MIN_OVERLAP && numbers_anchored(question, &claim.text, evidence)))
}

/// Verify `raw`, the answer to `question`, against `passages` (index 0 is citation [1]). With `check_support`
/// false only citation numbers are validated (the pre-claim-check behaviour).
pub fn verify(question: &str, raw: &str, passages: &[String], check_support: bool) -> Verification {
    let n = passages.len();
    let mut cl = claims(raw);
    for c in &mut cl {
        c.cites.retain(|k| (1..=n).contains(k));
    }
    let any_cited = cl.iter().any(|c| !c.cites.is_empty());
    if is_refusal(raw) && !any_cited {
        return Verification::refusal(vec![]);
    }

    // uncited sentences inherit the next citation in their paragraph, else the previous one
    let mut inherited: Vec<Vec<usize>> = cl.iter().map(|c| c.cites.clone()).collect();
    for i in 0..cl.len() {
        if inherited[i].is_empty() && !cl[i].absence {
            let mut j = i;
            while j < cl.len() {
                if !cl[j].cites.is_empty() {
                    inherited[i] = cl[j].cites.clone();
                    break;
                }
                if cl[j].sep == "\n" {
                    break;
                }
                j += 1;
            }
            if inherited[i].is_empty() {
                inherited[i] = (0..i)
                    .rev()
                    .find_map(|k| (!cl[k].cites.is_empty()).then(|| cl[k].cites.clone()))
                    .unwrap_or_default();
            }
        }
    }

    let mut kept: Vec<(Claim, Vec<usize>)> = Vec::new();
    let mut unsupported = Vec::new();
    let mut repaired = 0;
    for (c, cites) in cl.into_iter().zip(inherited) {
        if !check_support {
            if !cites.is_empty() || c.absence {
                kept.push((c, cites));
            } else {
                unsupported.push(c.text);
            }
            continue;
        }
        let joined = |ks: &[usize]| ks.iter().map(|k| passages[k - 1].as_str()).collect::<Vec<_>>().join("\n\n");
        // the model's own citation wins when it supports the sentence
        if !c.cites.is_empty() && supported(question, &c, &joined(&c.cites)) {
            kept.push((c.clone(), c.cites));
            continue;
        }
        if c.absence && numbers(&c.text).is_empty() {
            kept.push((c, vec![]));
            continue;
        }
        // otherwise attribute: inherited citation, best single passage, best pair (multi-hop)
        let overlap = |ks: &[usize]| support(&c.text, &joined(ks)).1;
        let mut options: Vec<Vec<usize>> = Vec::new();
        if !cites.is_empty() && supported(question, &c, &joined(&cites)) {
            options.push(cites.clone());
        }
        options.extend((1..=n).filter(|k| supported(question, &c, &passages[k - 1])).map(|k| vec![k]));
        let best = options.into_iter().reduce(|a, b| if overlap(&b) > overlap(&a) { b } else { a });
        let best = best.or_else(|| {
            let mut top: Vec<(usize, f64)> = (1..=n).map(|k| (k, overlap(&[k]))).collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<usize> = top.into_iter().take(4).map(|(k, _)| k).collect();
            (0..top.len())
                .flat_map(|a| (a + 1..top.len()).map(move |b| (a, b)))
                .map(|(a, b)| vec![top[a].min(top[b]), top[a].max(top[b])])
                .find(|ks| supported(question, &c, &joined(ks)))
        });
        match best {
            Some(ks) => {
                repaired += usize::from(ks != c.cites);
                kept.push((c, ks));
            }
            None => unsupported.push(c.text),
        }
    }

    // an answer needs at least one supported, cited sentence
    if !kept.iter().any(|(_, ks)| !ks.is_empty()) {
        return Verification::refusal(unsupported);
    }

    let mut answer = String::new();
    let mut cited: Vec<usize> = Vec::new();
    for (i, (c, ks)) in kept.iter().enumerate() {
        let marks: String = ks.iter().map(|k| format!("[{k}]")).collect();
        let text = c.text.trim();
        let body = match text.char_indices().last() {
            Some((p, ch)) if matches!(ch, '.' | '!' | '?') && !marks.is_empty() => {
                format!("{} {marks}{ch}", &text[..p])
            }
            _ if !marks.is_empty() => format!("{text} {marks}"),
            _ => text.to_string(),
        };
        answer.push_str(&body);
        if i + 1 < kept.len() {
            answer.push_str(if c.sep == "\n" { "\n" } else { " " });
        }
        for k in ks {
            if !cited.contains(k) {
                cited.push(*k);
            }
        }
    }
    Verification { answer, refused: false, unsupported, repaired, cited }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verify(raw: &str, passages: &[String], check_support: bool) -> Verification {
        super::verify("", raw, passages, check_support)
    }

    fn p(texts: &[&str]) -> Vec<String> {
        texts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn keeps_supported_cited_sentences() {
        let ps = p(&["Rust is memory safe without garbage collection.", "Rust compiles to fast native code."]);
        let v = verify("Rust is memory safe [1]. It compiles to fast native code [2][1].", &ps, true);
        assert!(!v.refused);
        assert_eq!(v.answer, "Rust is memory safe [1]. It compiles to fast native code [2][1].");
        assert_eq!(v.cited, vec![1, 2]);
    }

    #[test]
    fn invented_citation_numbers_are_removed_and_repaired() {
        let ps = p(&["Fact A is true here.", "Fact B holds as well."]);
        let v = verify("Fact A is true [1]. Fact B holds [7].", &ps, true);
        assert_eq!(v.answer, "Fact A is true [1]. Fact B holds [2].");
        assert_eq!(v.repaired, 1);
    }

    #[test]
    fn uncited_but_supported_answer_gets_a_citation() {
        // the real eval failure: correct answer, no [n]
        let ps = p(&[
            "Premium support responds within 1 hour.",
            "The warranty is 24 months for Atlas and 12 months for Pixie.",
        ]);
        let v = verify("The warranty for Pixie is 12 months.", &ps, true);
        assert!(!v.refused);
        assert_eq!(v.answer, "The warranty for Pixie is 12 months [2].");
    }

    #[test]
    fn hallucinated_number_is_dropped() {
        let ps = p(&["The warranty is 24 months for Atlas."]);
        let v = verify("The warranty for Atlas is 36 months [1].", &ps, true);
        assert!(v.refused);
        assert_eq!(v.unsupported, vec!["The warranty for Atlas is 36 months."]);
    }

    #[test]
    fn number_from_an_unrelated_sentence_is_not_support() {
        // the real eval failure (decisions.md 9.5): 2022 is when he left, not the release date
        let ps = p(&[
            "HeliosOS 3.2 was released in March 2024.",
            "HeliosOS runs on every robot. Daniel Reyes was the technology officer until he left in 2022.",
        ]);
        let v = verify("HeliosOS 3.2 was released in 2022 [1][2].", &ps, true);
        assert!(v.refused, "{v:?}");
        assert!(!verify("HeliosOS 3.2 was released in March 2024 [1].", &ps, true).refused);
    }

    #[test]
    fn the_question_supplies_the_subject_of_a_short_answer() {
        let ps = p(&[
            "Sentences are packed into pieces. Each new chunk repeats up to 150 characters. The overlap helps recall.",
        ]);
        let q = "What is the chunk overlap in characters?";
        assert!(!super::verify(q, "The overlap is 150 characters [1].", &ps, true).refused);
        // but it does not rescue a number from an unrelated fact
        let ps = p(&["HeliosOS 3.2 is the current version. Daniel Reyes left in 2022."]);
        assert!(
            super::verify("When was HeliosOS 3.2 released?", "HeliosOS 3.2 was released in 2022 [1].", &ps, true)
                .refused
        );
    }

    #[test]
    fn a_shared_unit_does_not_anchor_a_number() {
        let ps = p(&["The Atlas warranty covers all parts. The office lease runs for 36 months."]);
        assert!(verify("The Atlas warranty is 36 months [1].", &ps, true).refused);
    }

    #[test]
    fn pronoun_sentences_inherit_their_subject() {
        let ps = p(&["The Eiffel Tower stands in Paris. It dates from 1889."]);
        assert!(!verify("The Eiffel Tower in Paris was built in 1889 [1].", &ps, true).refused);
    }

    #[test]
    fn unsupported_sentence_is_dropped_but_rest_kept() {
        let ps = p(&["Atlas can carry a payload of 25 kg."]);
        let v = verify("Atlas carries 25 kg [1]. It was designed on Mars by aliens [1].", &ps, true);
        assert_eq!(v.answer, "Atlas carries 25 kg [1].");
        assert_eq!(v.unsupported.len(), 1);
    }

    #[test]
    fn uncited_answer_with_no_support_is_refused() {
        let v = verify("Rust was created in 1850 by monks.", &p(&["Rust is a language."]), true);
        assert!(v.refused);
        assert_eq!(v.answer, REFUSAL);
    }

    #[test]
    fn refusal_passes_through() {
        let v = verify("I don't know based on the provided documents.", &p(&["x"]), true);
        assert!(v.refused);
    }

    #[test]
    fn multi_hop_sentence_is_attributed_to_two_passages() {
        let ps = p(&["Brightmart deployed 60 Atlas robots in Gdansk.", "The warranty is 24 months for Atlas."]);
        let v = verify("The 60 robots Brightmart deployed have a 24 month warranty.", &ps, true);
        assert!(!v.refused, "{v:?}");
        assert!(v.answer.ends_with("[1][2]."), "{}", v.answer);
    }

    #[test]
    fn citation_at_paragraph_end_covers_earlier_sentences() {
        let ps = p(&["Helios was founded in 2014 in Rotterdam. It moved to Eindhoven in 2019."]);
        let v = verify("Helios was founded in 2014. It moved to Eindhoven in 2019 [1].", &ps, true);
        assert_eq!(v.answer, "Helios was founded in 2014 [1]. It moved to Eindhoven in 2019 [1].");
    }

    #[test]
    fn absence_statement_is_kept_alongside_facts() {
        let ps = p(&["Atlas costs 85,000 euros."]);
        let v = verify("Atlas costs 85,000 euros [1]. The documents do not mention the price of Pixie.", &ps, true);
        assert!(!v.refused);
        assert!(v.answer.contains("do not mention"));
        // absence only = refusal
        assert!(verify("The documents do not mention it.", &ps, true).refused);
    }

    #[test]
    fn decimals_and_thousands_separators() {
        let ps = p(&["Pixie weighs 1.2 kg and costs 1,200 euros."]);
        assert!(!verify("Pixie weighs 1.2 kg [1].", &ps, true).refused);
        assert!(!verify("It costs 1200 euros [1].", &ps, true).refused);
        assert!(verify("Pixie weighs 1.5 kg [1].", &ps, true).refused);
    }

    #[test]
    fn lists_keep_their_line_breaks() {
        let ps = p(&["Atlas runs HeliosOS 3.2.", "Pixie runs HeliosOS 3.2 too."]);
        let v = verify("- Atlas runs HeliosOS 3.2 [1]\n- Pixie runs HeliosOS 3.2 [2]", &ps, true);
        assert_eq!(v.answer, "- Atlas runs HeliosOS 3.2 [1]\n- Pixie runs HeliosOS 3.2 [2]");
    }

    #[test]
    fn citation_only_mode_keeps_cited_sentences() {
        let ps = p(&["a b c"]);
        let v = verify("Something unrelated [1]. Uncited claim.", &ps, false);
        assert_eq!(v.answer, "Something unrelated [1]. Uncited claim [1].");
    }
}
