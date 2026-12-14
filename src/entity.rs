//! Entity extraction output parsing, name normalisation and entity resolution.
//!
//! Resolution decides when two surface forms are the same node, e.g. "Helios" and
//! "Helios Robotics". Measured on nomic-embed-text, name-embedding similarity does
//! not separate true from false merges (Helios~Helios Robotics 0.89 but also
//! Atlas~Atlas Mountains 0.89, Paris~Paris Hilton 0.83, Maria~Maria Okafor only
//! 0.75), so embeddings are only used to *find* candidates; the decision is rules:
//!   1. same specific type (an unknown type never merges)
//!   2. a name rule: one name's tokens are a prefix of the other's, or one is the
//!      acronym of the other ("ros" ~ "robot operating system"); inside one
//!      document a single-token person name also matches a surname ("okafor")
//!   3. an unambiguous target: "Daniel" is not merged when both "Daniel Reyes"
//!      and "Daniel Park" are present
//!   4. a loose similarity floor (`threshold`) as a sanity check
//!
//! Across documents single-token person names never merge (first names are not identities).

use crate::rerank::cosine;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const TYPES: &[&str] = &["PERSON", "ORGANIZATION", "PRODUCT", "PLACE", "TECHNOLOGY", "EVENT", "CONCEPT", "OTHER"];

#[derive(Debug, Clone, PartialEq)]
pub struct ExtractedEntity {
    /// surface form as written in the text
    pub name: String,
    pub kind: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Extraction {
    pub entities: Vec<ExtractedEntity>,
    /// (source, relation, target), surface forms
    pub relations: Vec<(String, String, String)>,
}

/// Canonical key of an entity name: lowercase, single spaces, no possessive, no
/// leading article, no surrounding punctuation.
pub fn norm_entity(name: &str) -> String {
    let s = name.replace(['\u{2019}', '\u{2018}'], "'").to_lowercase();
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    let edge = |c: char| !c.is_alphanumeric() && c != '+' && c != '#';
    let s = s.trim_matches(edge);
    let s = s.strip_suffix("'s").unwrap_or(s);
    let s = s.strip_prefix("the ").unwrap_or(s);
    s.trim_matches(edge).to_string()
}

fn norm_type(t: &str) -> String {
    let t = t.trim().to_uppercase();
    let t = match t.as_str() {
        "ORG" | "COMPANY" | "ORGANISATION" => "ORGANIZATION",
        "LOCATION" | "CITY" | "COUNTRY" | "GPE" => "PLACE",
        "PER" | "PEOPLE" => "PERSON",
        "TECH" => "TECHNOLOGY",
        other => other,
    };
    if TYPES.contains(&t) { t.to_string() } else { "OTHER".to_string() }
}

/// Most entities and relations asked for per chunk. Small models sometimes repeat the same items until
/// the token limit; a server that enforces the schema ends the list here instead (decisions.md 3.11).
const MAX_ITEMS: usize = 20;

/// JSON schema of the extractor's reply.
pub fn extraction_schema() -> Value {
    let text = json!({ "type": "string" });
    json!({
        "type": "object",
        "properties": {
            "entities": { "type": "array", "maxItems": MAX_ITEMS, "items": {
                "type": "object",
                "properties": { "name": text, "type": { "type": "string", "enum": TYPES } },
                "required": ["name", "type"],
            }},
            "relations": { "type": "array", "maxItems": MAX_ITEMS, "items": {
                "type": "object",
                "properties": { "source": text, "relation": text, "target": text },
                "required": ["source", "relation", "target"],
            }},
        },
        "required": ["entities", "relations"],
    })
}

/// Close JSON that was cut off mid-output: keep everything up to the last complete object or array.
fn close_truncated(raw: &str) -> Option<String> {
    let mut open: Vec<char> = Vec::new();
    let mut best = None;
    let (mut in_string, mut escaped) = (false, false);
    for (i, c) in raw.char_indices() {
        if in_string {
            match c {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match c {
            '"' => in_string = true,
            '{' => open.push('}'),
            '[' => open.push(']'),
            '}' | ']' => {
                if open.pop() != Some(c) {
                    return None;
                }
                best = Some((i + 1, open.clone()));
            }
            _ => {}
        }
    }
    let (end, open) = best?;
    Some(raw[..end].chars().chain(open.into_iter().rev()).collect())
}

/// Parse the extractor's JSON. Entities may be strings or `{name, type}` objects. Cut-off output
/// keeps its complete items, and repeated items count once.
/// Anything not literally present in `source` is dropped (model inventions), and
/// relation endpoints are added as entities so they get MENTIONS edges.
pub fn parse_extraction(raw: &str, source: &str) -> Extraction {
    let parsed = serde_json::from_str::<Value>(raw).ok();
    let Some(v) = parsed.or_else(|| serde_json::from_str(&close_truncated(raw)?).ok()) else {
        return Extraction::default();
    };
    let lower = source.to_lowercase();
    let in_text = |s: &str| {
        let t = s.trim().to_lowercase();
        t.chars().filter(|c| c.is_alphanumeric()).count() >= 2 && lower.contains(&t)
    };

    let mut entities: Vec<ExtractedEntity> = Vec::new();
    let mut add = |name: &str, kind: &str| {
        let name = name.trim();
        if in_text(name) && !entities.iter().any(|e| norm_entity(&e.name) == norm_entity(name)) {
            entities.push(ExtractedEntity { name: name.to_string(), kind: norm_type(kind) });
        }
    };
    for e in v["entities"].as_array().into_iter().flatten() {
        match e {
            Value::String(s) => add(s, "OTHER"),
            Value::Object(o) => {
                if let Some(n) = o.get("name").and_then(Value::as_str) {
                    add(n, o.get("type").and_then(Value::as_str).unwrap_or("OTHER"));
                }
            }
            _ => {}
        }
    }
    let mut seen = HashSet::new();
    let relations: Vec<(String, String, String)> = v["relations"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let (s, rel, t) = (r["source"].as_str()?, r["relation"].as_str()?, r["target"].as_str()?);
            let ok = in_text(s) && in_text(t) && !rel.trim().is_empty() && norm_entity(s) != norm_entity(t);
            ok.then(|| (s.trim().to_string(), rel.trim().to_lowercase(), t.trim().to_string()))
        })
        .filter(|r| seen.insert(r.clone()))
        .collect();
    for (s, _, t) in &relations {
        add(s, "OTHER");
        add(t, "OTHER");
    }
    Extraction { entities, relations }
}

/// Name rule (keys are normalised). `within_doc` allows person surname matches.
pub fn names_compatible(a: &str, b: &str, kind: &str, within_doc: bool) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let st: Vec<&str> = short.split_whitespace().collect();
    let lt: Vec<&str> = long.split_whitespace().collect();
    if st.is_empty() || lt.is_empty() {
        return false;
    }
    if st.len() == 1 && kind == "PERSON" {
        // "maria" / "okafor" ~ "maria okafor", but only inside one document
        return within_doc && lt.len() > 1 && (lt[0] == st[0] || lt[lt.len() - 1] == st[0]);
    }
    if lt.len() > st.len() && lt[..st.len()] == st[..] {
        return true;
    }
    st.len() == 1 && is_acronym(short, long)
}

fn is_acronym(short: &str, long: &str) -> bool {
    let initials: String = long
        .split(|c: char| c.is_whitespace() || c == '-')
        .filter(|w| !w.is_empty() && !matches!(*w, "of" | "and" | "the" | "for" | "&"))
        .filter_map(|w| w.chars().next())
        .collect();
    short.len() >= 2 && initials.len() >= 2 && short == initials
}

/// Same specific type; OTHER (unknown) never merges.
pub fn types_compatible(a: &str, b: &str) -> bool {
    a == b && a != "OTHER"
}

/// One entity of a document, ready for resolution.
#[derive(Debug, Clone)]
pub struct LocalEntity {
    pub key: String,
    pub label: String,
    pub kind: String,
    pub embedding: Vec<f64>,
}

/// Within-document resolution. Returns key -> canonical key for every merged key
/// (keys that map to themselves are omitted). Shorter names merge into longer ones.
pub fn resolve_local(ents: &[LocalEntity], threshold: f64) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for e in ents {
        let targets: Vec<&LocalEntity> = ents
            .iter()
            .filter(|o| {
                o.key != e.key
                    && o.key.len() > e.key.len()
                    && names_compatible(&e.key, &o.key, &e.kind, true)
                    && types_compatible(&e.kind, &o.kind)
                    && cosine(&e.embedding, &o.embedding) >= threshold
            })
            .collect();
        if let [only] = targets[..] {
            out.insert(e.key.clone(), only.key.clone());
        }
    }
    // follow chains: a -> b -> c becomes a -> c
    let snapshot = out.clone();
    for v in out.values_mut() {
        let mut seen = 0;
        while let Some(next) = snapshot.get(v.as_str()) {
            *v = next.clone();
            seen += 1;
            if seen > 8 {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalises_names() {
        assert_eq!(norm_entity("  The  Helios Robotics's "), "helios robotics");
        assert_eq!(norm_entity("\"Atlas\","), "atlas");
        assert_eq!(norm_entity("C++"), "c++");
        assert_eq!(norm_entity("Maria\u{2019}s"), "maria");
    }

    #[test]
    fn name_rule() {
        assert!(names_compatible("helios", "helios robotics", "ORGANIZATION", false));
        assert!(names_compatible("ros", "robot operating system", "TECHNOLOGY", false));
        assert!(!names_compatible("robotics", "helios robotics", "ORGANIZATION", true));
        assert!(!names_compatible("atlas", "pixie", "PRODUCT", true));
        assert!(!names_compatible("helios os", "helios robotics", "ORGANIZATION", true));
        assert!(!names_compatible("helios", "heliosos", "PRODUCT", true));
    }

    #[test]
    fn person_names_merge_only_within_a_document() {
        assert!(names_compatible("maria", "maria okafor", "PERSON", true));
        assert!(names_compatible("okafor", "maria okafor", "PERSON", true));
        assert!(!names_compatible("maria", "maria okafor", "PERSON", false));
        assert!(names_compatible("maria okafor", "maria okafor", "PERSON", false));
    }

    #[test]
    fn unknown_or_different_types_never_merge() {
        assert!(types_compatible("PLACE", "PLACE"));
        assert!(!types_compatible("PLACE", "PERSON")); // Paris ~ Paris Hilton
        assert!(!types_compatible("OTHER", "OTHER"));
    }

    #[test]
    fn extraction_drops_invented_entities_and_reads_types() {
        let raw = r#"{"entities":[{"name":"Neo4j","type":"technology"},"Atlantis"],
                     "relations":[{"source":"Neo4j","relation":"Stores","target":"graphs"},
                                  {"source":"Neo4j","relation":"owns","target":"Mars"}]}"#;
        let ex = parse_extraction(raw, "Neo4j stores graphs natively.");
        assert_eq!(ex.entities[0], ExtractedEntity { name: "Neo4j".into(), kind: "TECHNOLOGY".into() });
        assert_eq!(ex.relations, vec![("Neo4j".into(), "stores".into(), "graphs".into())]);
        // relation endpoint added as an entity, invented "Atlantis" dropped
        assert_eq!(ex.entities.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), vec!["Neo4j", "graphs"]);
    }

    #[test]
    fn extraction_survives_garbage() {
        assert_eq!(parse_extraction("not json", "text"), Extraction::default());
        assert_eq!(parse_extraction("{]", "text"), Extraction::default());
        assert_eq!(parse_extraction("{\"entities\": [{\"name\": \"te", "text"), Extraction::default());
    }

    #[test]
    fn schema_keeps_the_field_order_of_the_prompt() {
        let s = extraction_schema()["properties"]["relations"]["items"]["properties"].to_string();
        let pos = |k: &str| s.find(&format!("\"{k}\":")).unwrap();
        assert!(pos("source") < pos("relation") && pos("relation") < pos("target"));
    }

    #[test]
    fn cut_off_extraction_keeps_complete_items_once() {
        let raw = r#"{"entities": [{"name": "ROS", "type": "TECHNOLOGY"}, {"name": "a \"}] b", "type": "OTHER"}],
                     "relations": [{"source": "ROS", "relation": "runs on", "target": "Linux"},
                                   {"source": "ROS", "relation": "runs on", "target": "Linux"},
                                   {"source": "ROS", "relation": "runs on", "tar"#;
        let ex = parse_extraction(raw, "ROS runs on Linux.");
        assert_eq!(ex.relations, vec![("ROS".into(), "runs on".into(), "Linux".into())]);
        assert_eq!(ex.entities.iter().map(|e| e.name.as_str()).collect::<Vec<_>>(), vec!["ROS", "Linux"]);

        let in_entities = r#"{"entities": [{"name": "ROS", "type": "TECHNOLOGY"}, {"name": "Lin"#;
        assert_eq!(parse_extraction(in_entities, "ROS runs on Linux.").entities.len(), 1);
    }

    fn le(key: &str, kind: &str, emb: Vec<f64>) -> LocalEntity {
        LocalEntity { key: key.into(), label: key.into(), kind: kind.into(), embedding: emb }
    }

    #[test]
    fn local_resolution_merges_unambiguous_short_names() {
        let ents = vec![
            le("helios", "ORGANIZATION", vec![1.0, 0.1]),
            le("helios robotics", "ORGANIZATION", vec![1.0, 0.0]),
            le("daniel", "PERSON", vec![0.0, 1.0]),
            le("daniel reyes", "PERSON", vec![0.0, 1.0]),
            le("daniel park", "PERSON", vec![0.0, 1.0]),
            le("atlas", "PRODUCT", vec![0.5, 0.5]),
            le("atlas group", "ORGANIZATION", vec![0.5, 0.5]),
            le("okafor", "PERSON", vec![0.2, 0.9]),
            le("maria okafor", "PERSON", vec![0.2, 0.9]),
        ];
        let m = resolve_local(&ents, 0.8);
        assert_eq!(m.get("helios").map(String::as_str), Some("helios robotics"));
        assert!(!m.contains_key("daniel"), "ambiguous: two Daniels");
        assert!(!m.contains_key("atlas"), "different types");
        assert_eq!(m.get("okafor").map(String::as_str), Some("maria okafor"));
    }

    #[test]
    fn local_resolution_respects_similarity_threshold() {
        let ents = vec![le("apple", "CONCEPT", vec![1.0, 0.0]), le("apple pie", "CONCEPT", vec![0.0, 1.0])];
        assert!(resolve_local(&ents, 0.8).is_empty());
    }
}
