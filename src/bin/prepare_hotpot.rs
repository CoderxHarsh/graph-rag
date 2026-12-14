//! Build an eval dataset from HotpotQA (distractor setting, dev split).
//!
//!   cargo run --release --bin prepare_hotpot -- [--input-dir eval/data] [--n 100]
//!       [--unanswerable 25] [--seed 7] [--out eval/hotpot_dataset.json]
//!
//! Input: Hugging Face datasets-server pages (`hf_rows_*.json`) of `hotpotqa/hotpot_qa`,
//! config `distractor`, split `validation`; see eval/README.md for the download command.
//!
//! - answerable: `n` questions; the corpus gets all 10 of their paragraphs (2 gold + 8
//!   distractors chosen by HotpotQA to be lexically similar). Gold phrases are the
//!   supporting-fact sentences, answer keyword is the answer string.
//! - unanswerable: questions whose gold paragraphs are *not* in the corpus but whose
//!   distractors are, and whose answer string appears nowhere in the corpus. The model
//!   sees topically close text and must still refuse. (Wikipedia facts may be in the
//!   model's weights, so this also tests that it does not answer from memory.)

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::env;

struct Item {
    id: String,
    question: String,
    answer: String,
    kind: String,
    level: String,
    /// (title, sentences)
    paragraphs: Vec<(String, Vec<String>)>,
    /// (title, sentence index)
    support: Vec<(String, usize)>,
}

impl Item {
    fn gold_titles(&self) -> HashSet<&str> {
        self.support.iter().map(|(t, _)| t.as_str()).collect()
    }
    fn text_of(&self, title: &str) -> Option<String> {
        self.paragraphs.iter().find(|(t, _)| t == title).map(|(_, s)| s.concat().trim().to_string())
    }
    fn gold_sentences(&self) -> Vec<String> {
        self.support
            .iter()
            .filter_map(|(t, i)| self.paragraphs.iter().find(|(pt, _)| pt == t).and_then(|(_, s)| s.get(*i)))
            .map(|s| s.trim().to_string())
            .filter(|s| s.chars().filter(|c| c.is_alphanumeric()).count() >= 8)
            .collect()
    }
}

fn parse_row(r: &Value) -> Option<Item> {
    let ctx = &r["context"];
    let titles = ctx["title"].as_array()?;
    let sents = ctx["sentences"].as_array()?;
    let paragraphs = titles
        .iter()
        .zip(sents)
        .filter_map(|(t, s)| {
            Some((t.as_str()?.to_string(), s.as_array()?.iter().filter_map(|x| x.as_str().map(String::from)).collect()))
        })
        .collect();
    let sf = &r["supporting_facts"];
    let support = sf["title"]
        .as_array()?
        .iter()
        .zip(sf["sent_id"].as_array()?)
        .filter_map(|(t, i)| Some((t.as_str()?.to_string(), i.as_u64()? as usize)))
        .collect();
    Some(Item {
        id: r["id"].as_str()?.to_string(),
        question: r["question"].as_str()?.to_string(),
        answer: r["answer"].as_str()?.to_string(),
        kind: r["type"].as_str()?.to_string(),
        level: r["level"].as_str().unwrap_or_default().to_string(),
        paragraphs,
        support,
    })
}

/// xorshift64*: deterministic shuffling without a dependency.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let dir = opt("--input-dir").unwrap_or_else(|| "eval/data".into());
    let n: usize = opt("--n").and_then(|v| v.parse().ok()).unwrap_or(100);
    let n_un: usize = opt("--unanswerable").and_then(|v| v.parse().ok()).unwrap_or(25);
    let seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(7);
    let out = opt("--out").unwrap_or_else(|| "eval/hotpot_dataset.json".into());

    let mut items = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .with_context(|| format!("reading {dir}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name().and_then(|f| f.to_str()).is_some_and(|f| f.starts_with("hf_rows_") && f.ends_with(".json"))
        })
        .collect();
    files.sort();
    for f in &files {
        let v: Value =
            serde_json::from_str(&std::fs::read_to_string(f)?).with_context(|| format!("parsing {}", f.display()))?;
        items.extend(v["rows"].as_array().into_iter().flatten().filter_map(|r| parse_row(&r["row"])));
    }
    if items.len() < n + n_un {
        bail!("only {} questions in {dir}; download more pages", items.len());
    }
    items.sort_by(|a, b| a.id.cmp(&b.id));
    Rng(seed.max(1)).shuffle(&mut items);

    // answerable questions and the corpus they define
    let (answerable, rest) = items.split_at(n);
    let mut docs: BTreeMap<String, String> = BTreeMap::new();
    for it in answerable {
        for (title, _) in &it.paragraphs {
            if let Some(text) = it.text_of(title).filter(|t| !t.is_empty()) {
                docs.entry(title.clone()).or_insert(text);
            }
        }
    }

    // unanswerable: gold paragraphs absent, distractors added, answer absent from the corpus
    let mut unanswerable: Vec<&Item> = Vec::new();
    for it in rest {
        if unanswerable.len() >= n_un {
            break;
        }
        let ans = it.answer.to_lowercase();
        if ans == "yes" || ans == "no" || it.gold_titles().iter().any(|t| docs.contains_key(*t)) {
            continue;
        }
        let mut extra: Vec<(String, String)> = it
            .paragraphs
            .iter()
            .filter(|(t, _)| !it.gold_titles().contains(t.as_str()))
            .filter_map(|(t, _)| it.text_of(t).map(|x| (t.clone(), x)))
            .collect();
        extra.retain(|(t, _)| !docs.contains_key(t));
        let leaks = docs.values().chain(extra.iter().map(|(_, x)| x)).any(|x| x.to_lowercase().contains(&ans));
        if leaks {
            continue;
        }
        docs.extend(extra);
        unanswerable.push(it);
    }
    // adding distractors must not have made an earlier unanswerable question answerable
    unanswerable.retain(|it| {
        let ans = it.answer.to_lowercase();
        !it.gold_titles().iter().any(|t| docs.contains_key(*t))
            && !docs.values().any(|x| x.to_lowercase().contains(&ans))
    });

    let mut questions: Vec<Value> = answerable
        .iter()
        .map(|it| {
            json!({
                "id": format!("hp_{}", &it.id[..it.id.len().min(10)]),
                "category": it.kind,
                "level": it.level,
                "question": it.question,
                "answerable": true,
                "gold_phrases": it.gold_sentences(),
                "answer_keywords": [it.answer],
                "reference": it.answer,
            })
        })
        .collect();
    questions.extend(unanswerable.iter().map(|it| {
        json!({
            "id": format!("hpu_{}", &it.id[..it.id.len().min(10)]),
            "category": "unanswerable",
            "level": it.level,
            "question": it.question,
            "answerable": false,
            "reference": it.answer,
        })
    }));
    let documents: Vec<Value> = docs.iter().map(|(t, x)| json!({ "title": t, "text": x })).collect();
    let ds = json!({
        "name": format!("HotpotQA dev (distractor), {n} answerable + {} unanswerable, seed {seed}", unanswerable.len()),
        "source": "hotpotqa/hotpot_qa (CC BY-SA 4.0), distractor/validation",
        "documents": documents,
        "questions": questions,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&ds)?)?;
    let kinds = answerable.iter().fold(BTreeMap::<&str, usize>::new(), |mut m, it| {
        *m.entry(it.kind.as_str()).or_default() += 1;
        m
    });
    eprintln!(
        "wrote {out}: {} documents, {} answerable {kinds:?}, {} unanswerable",
        documents.len(),
        answerable.len(),
        unanswerable.len()
    );
    Ok(())
}
