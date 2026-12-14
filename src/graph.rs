//! Neo4j access layer.
//!
//! Schema:
//!   (:Document {id, title, hash})-[:HAS_CHUNK]->(:Chunk {id, idx, text, doc_title, embedding, page, page_end})
//!   (page and page_end only for paged documents)
//!   (:Chunk)-[:NEXT]->(:Chunk)                                  reading order
//!   (:Chunk)-[:MENTIONS]->(:Entity {name, label, type, aliases, embedding})
//!   (:Entity)-[:RELATED {type, chunk_id}]->(:Entity)             facts, with provenance
//!
//! Writes for one document happen in a single transaction with one `UNWIND`
//! statement per kind of node/edge, so ingest cost does not grow with round trips.

use anyhow::{Context, Result, bail};
use neo4rs::{BoltType, Graph, Query, Row, query};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Clone)]
pub struct Store {
    graph: Graph,
}

#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    pub id: String,
    pub doc: String,
    pub index: i64,
    /// first and last page (1-based), for chunks of paged documents
    pub pages: Option<(i64, i64)>,
    pub text: String,
    #[serde(skip)]
    pub embedding: Vec<f64>,
    /// 0-based rank in the vector / fulltext lists, if the chunk appeared there
    pub vector_rank: Option<usize>,
    pub fulltext_rank: Option<usize>,
    /// found by walking the graph (neighbouring chunk, shared or related entity)
    pub via_graph: bool,
}

/// One extracted fact with the chunk it came from.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Fact {
    pub source: String,
    pub relation: String,
    pub target: String,
    pub chunk_id: String,
    /// citation number of the passage the fact came from (set by the answer pipeline)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub passage: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DocumentInfo {
    pub id: String,
    pub title: String,
    pub chunks: i64,
}

pub struct NewChunk {
    pub id: String,
    pub text: String,
    pub pages: Option<(usize, usize)>,
    pub embedding: Vec<f64>,
}

pub struct NewEntity {
    pub key: String,
    pub label: String,
    pub kind: String,
    pub embedding: Vec<f64>,
    pub aliases: Vec<String>,
}

pub struct NewDocument {
    pub id: String,
    pub title: String,
    pub hash: String,
    pub chunks: Vec<NewChunk>,
    pub entities: Vec<NewEntity>,
    /// (chunk id, entity key)
    pub mentions: Vec<(String, String)>,
    /// (chunk id, source key, relation, target key)
    pub relations: Vec<(String, String, String, String)>,
}

/// Existing entity close to a new one (for resolution).
#[derive(Debug, Clone)]
pub struct EntityMatch {
    pub query_key: String,
    pub key: String,
    pub kind: String,
    pub score: f64,
}

/// Build a Bolt map from `key => value` pairs.
macro_rules! bmap {
    ($($k:expr => $v:expr),* $(,)?) => {{
        let mut m: HashMap<String, BoltType> = HashMap::new();
        $( m.insert($k.to_string(), $v.into()); )*
        m
    }};
}

/// Lucene query from user text: content words OR-ed, operators impossible.
fn lucene_safe(q: &str) -> String {
    crate::rerank::tokenize(q).join(" OR ")
}

fn candidate(row: &Row) -> Result<Candidate> {
    Ok(Candidate {
        id: row.get("id")?,
        doc: row.get("title")?,
        index: row.get("idx")?,
        pages: row.get::<Option<i64>>("page")?.zip(row.get::<Option<i64>>("page_end")?),
        text: row.get("text")?,
        embedding: row.get("emb")?,
        vector_rank: None,
        fulltext_rank: None,
        via_graph: false,
    })
}

const RETURN_CHUNK: &str = "RETURN c.id AS id, c.text AS text, c.idx AS idx, c.page AS page, c.page_end AS page_end, \
    c.embedding AS emb, d.title AS title";

impl Store {
    pub async fn connect(uri: &str, user: &str, pass: &str) -> Result<Self> {
        let graph = Graph::new(uri, user, pass).await.context("connecting to Neo4j")?;
        Ok(Self { graph })
    }

    async fn rows(&self, q: Query) -> Result<Vec<Row>> {
        let mut stream = self.graph.execute(q).await?;
        let mut out = Vec::new();
        while let Some(row) = stream.next().await? {
            out.push(row);
        }
        Ok(out)
    }

    pub async fn ping(&self) -> Result<()> {
        self.rows(query("RETURN 1 AS ok")).await.map(|_| ())
    }

    pub async fn init_schema(&self, dim: usize) -> Result<()> {
        // an existing vector index with another dimension means the embedding model changed
        for name in ["chunk_embedding", "entity_embedding"] {
            let rows = self
                .rows(query("SHOW INDEXES YIELD name, options WHERE name = $n RETURN options").param("n", name))
                .await?;
            if let Some(r) = rows.first() {
                let opts: serde_json::Value = r.get::<BoltType>("options").ok().map(bolt_to_json).unwrap_or_default();
                let have = opts["indexConfig"]["vector.dimensions"].as_i64();
                if let Some(have) = have.filter(|h| *h as usize != dim) {
                    bail!(
                        "vector index {name} has dimension {have} but the embedding model produces {dim}. \
                         The embedding model changed: drop the index (DROP INDEX {name}) and re-ingest."
                    );
                }
            }
        }
        let vector = |name: &str, label: &str| {
            format!(
                "CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.embedding) \
                 OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
            )
        };
        let stmts = [
            "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE".to_string(),
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE".to_string(),
            "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE".to_string(),
            "CREATE INDEX doc_hash IF NOT EXISTS FOR (d:Document) ON (d.hash)".to_string(),
            "CREATE INDEX related_chunk IF NOT EXISTS FOR ()-[r:RELATED]-() ON (r.chunk_id)".to_string(),
            "CREATE FULLTEXT INDEX chunk_fulltext IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text, c.doc_title]"
                .to_string(),
            vector("chunk_embedding", "Chunk"),
            vector("entity_embedding", "Entity"),
        ];
        for s in stmts {
            self.graph.run(query(&s)).await.with_context(|| format!("schema: {s}"))?;
        }
        Ok(())
    }

    pub async fn find_by_hash(&self, hash: &str) -> Result<Option<DocumentInfo>> {
        let rows = self
            .rows(
                query(
                    "MATCH (d:Document {hash: $h}) \
                     RETURN d.id AS id, d.title AS title, COUNT { (d)-[:HAS_CHUNK]->() } AS chunks LIMIT 1",
                )
                .param("h", hash),
            )
            .await?;
        rows.first().map(doc_info).transpose()
    }

    /// Store one document, its chunks and its knowledge graph in one transaction.
    pub async fn save_document(&self, doc: &NewDocument) -> Result<()> {
        let chunks: Vec<HashMap<String, BoltType>> = doc
            .chunks
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut m = bmap! { "id" => c.id.as_str(), "idx" => i as i64, "text" => c.text.as_str(), "emb" => c.embedding.clone() };
                // without pages the keys stay absent, which Cypher reads as null (property not set)
                if let Some((first, last)) = c.pages {
                    m.extend(bmap! { "page" => first as i64, "page_end" => last as i64 });
                }
                m
            })
            .collect();
        let next: Vec<HashMap<String, BoltType>> =
            doc.chunks.windows(2).map(|w| bmap! { "a" => w[0].id.as_str(), "b" => w[1].id.as_str() }).collect();
        let entities: Vec<HashMap<String, BoltType>> = doc
            .entities
            .iter()
            .map(|e| {
                bmap! {
                    "key" => e.key.as_str(), "label" => e.label.as_str(), "type" => e.kind.as_str(),
                    "emb" => e.embedding.clone(), "aliases" => e.aliases.clone(),
                }
            })
            .collect();
        let mentions: Vec<HashMap<String, BoltType>> =
            doc.mentions.iter().map(|(c, e)| bmap! { "c" => c.as_str(), "e" => e.as_str() }).collect();
        let relations: Vec<HashMap<String, BoltType>> = doc
            .relations
            .iter()
            .map(|(c, a, r, b)| bmap! { "c" => c.as_str(), "a" => a.as_str(), "r" => r.as_str(), "b" => b.as_str() })
            .collect();

        let mut txn = self.graph.start_txn().await?;
        txn.run(
            query("CREATE (:Document {id: $id, title: $title, hash: $hash})")
                .param("id", doc.id.as_str())
                .param("title", doc.title.as_str())
                .param("hash", doc.hash.as_str()),
        )
        .await?;
        txn.run(
            query(
                "MATCH (d:Document {id: $doc}) UNWIND $chunks AS ch \
                 CREATE (d)-[:HAS_CHUNK]->(:Chunk {id: ch.id, idx: ch.idx, text: ch.text, \
                                                   doc_title: d.title, embedding: ch.emb, \
                                                   page: ch.page, page_end: ch.page_end})",
            )
            .param("doc", doc.id.as_str())
            .param("chunks", chunks),
        )
        .await
        .context("storing chunks")?;
        if !next.is_empty() {
            txn.run(
                query("UNWIND $pairs AS p MATCH (a:Chunk {id: p.a}), (b:Chunk {id: p.b}) CREATE (a)-[:NEXT]->(b)")
                    .param("pairs", next),
            )
            .await?;
        }
        if !entities.is_empty() {
            txn.run(
                query(
                    "UNWIND $ents AS e \
                     MERGE (n:Entity {name: e.key}) \
                     ON CREATE SET n.label = e.label, n.type = e.type, n.embedding = e.emb, n.aliases = [] \
                     ON MATCH SET n.type = CASE WHEN n.type IS NULL OR n.type = 'OTHER' THEN e.type ELSE n.type END \
                     SET n.aliases = reduce(acc = coalesce(n.aliases, []), a IN e.aliases | \
                                            CASE WHEN a IN acc OR a = n.name THEN acc ELSE acc + a END)",
                )
                .param("ents", entities),
            )
            .await
            .context("storing entities")?;
        }
        if !mentions.is_empty() {
            txn.run(
                query("UNWIND $m AS m MATCH (c:Chunk {id: m.c}), (e:Entity {name: m.e}) MERGE (c)-[:MENTIONS]->(e)")
                    .param("m", mentions),
            )
            .await?;
        }
        if !relations.is_empty() {
            txn.run(
                query(
                    "UNWIND $r AS r MATCH (a:Entity {name: r.a}), (b:Entity {name: r.b}) \
                     MERGE (a)-[:RELATED {type: r.r, chunk_id: r.c}]->(b)",
                )
                .param("r", relations),
            )
            .await?;
        }
        txn.commit().await?;
        Ok(())
    }

    /// Delete a document, its chunks, the facts extracted from them, and entities
    /// no longer mentioned anywhere. Returns false if the id does not exist.
    pub async fn delete_document(&self, id: &str) -> Result<bool> {
        let rows = self
            .rows(
                // grouping by d.id yields no row (rather than one empty row) for an unknown id
                query(
                    "MATCH (d:Document {id: $id}) OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk) \
                     RETURN d.id AS id, collect(c.id) AS ids",
                )
                .param("id", id),
            )
            .await?;
        let Some(row) = rows.first() else { return Ok(false) };
        let chunk_ids: Vec<String> = row.get("ids")?;
        let mut txn = self.graph.start_txn().await?;
        txn.run(query("MATCH ()-[r:RELATED]->() WHERE r.chunk_id IN $ids DELETE r").param("ids", chunk_ids.clone()))
            .await?;
        // collect entities first so only ones touched by this document are checked for orphaning
        txn.run(
            query(
                "MATCH (c:Chunk) WHERE c.id IN $ids \
                 OPTIONAL MATCH (c)-[:MENTIONS]->(e:Entity) \
                 WITH collect(DISTINCT e) AS ents, collect(c) AS cs \
                 FOREACH (c IN cs | DETACH DELETE c) \
                 WITH ents UNWIND ents AS e \
                 WITH e WHERE NOT (e)<-[:MENTIONS]-() \
                 DETACH DELETE e",
            )
            .param("ids", chunk_ids),
        )
        .await?;
        txn.run(query("MATCH (d:Document {id: $id}) DETACH DELETE d").param("id", id)).await?;
        txn.commit().await?;
        Ok(true)
    }

    pub async fn list_documents(&self) -> Result<Vec<DocumentInfo>> {
        let rows = self
            .rows(query(
                "MATCH (d:Document) RETURN d.id AS id, d.title AS title, \
                 COUNT { (d)-[:HAS_CHUNK]->() } AS chunks ORDER BY title",
            ))
            .await?;
        rows.iter().map(doc_info).collect()
    }

    pub async fn vector_search(&self, emb: &[f64], k: usize) -> Result<Vec<Candidate>> {
        let q = query(&format!(
            "CALL db.index.vector.queryNodes('chunk_embedding', $k, $emb) YIELD node AS c, score \
             MATCH (d:Document)-[:HAS_CHUNK]->(c) {RETURN_CHUNK} ORDER BY score DESC"
        ))
        .param("k", k as i64)
        .param("emb", emb.to_vec());
        let mut out = Vec::new();
        for (rank, row) in self.rows(q).await?.iter().enumerate() {
            let mut c = candidate(row)?;
            c.vector_rank = Some(rank);
            out.push(c);
        }
        Ok(out)
    }

    pub async fn fulltext_search(&self, text: &str, k: usize) -> Result<Vec<Candidate>> {
        let lucene = lucene_safe(text);
        if lucene.is_empty() {
            return Ok(vec![]);
        }
        let q = query(&format!(
            "CALL db.index.fulltext.queryNodes('chunk_fulltext', $q, {{limit: $k}}) YIELD node AS c, score \
             MATCH (d:Document)-[:HAS_CHUNK]->(c) {RETURN_CHUNK} ORDER BY score DESC"
        ))
        .param("q", lucene)
        .param("k", k as i64);
        let mut out = Vec::new();
        for (rank, row) in self.rows(q).await?.iter().enumerate() {
            let mut c = candidate(row)?;
            c.fulltext_rank = Some(rank);
            out.push(c);
        }
        Ok(out)
    }

    /// Graph expansion around seed chunks. Candidates are chunks that
    ///   - are directly before/after a seed (weight 1),
    ///   - mention an entity a seed mentions (weight 1 per shared entity),
    ///   - mention an entity RELATED to one a seed mentions (weight 0.5): the multi-hop step.
    ///
    /// Entities mentioned by more than `max_degree` chunks are skipped: hubs ("the
    /// company") connect everything and would flood the candidate list.
    pub async fn expand(&self, seed_ids: &[String], limit: usize, max_degree: usize) -> Result<Vec<Candidate>> {
        if seed_ids.is_empty() || limit == 0 {
            return Ok(vec![]);
        }
        let q = query(&format!(
            "MATCH (s:Chunk) WHERE s.id IN $ids \
             CALL (s) {{ \
               MATCH (s)-[:NEXT]-(c:Chunk) RETURN c, 1.0 AS w \
               UNION ALL \
               MATCH (s)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(c:Chunk) \
               WHERE c <> s AND COUNT {{ (e)<-[:MENTIONS]-() }} <= $maxdeg RETURN c, 1.0 AS w \
               UNION ALL \
               MATCH (s)-[:MENTIONS]->(e:Entity)-[:RELATED]-(f:Entity)<-[:MENTIONS]-(c:Chunk) \
               WHERE c <> s AND e <> f AND COUNT {{ (f)<-[:MENTIONS]-() }} <= $maxdeg RETURN c, 0.5 AS w \
             }} \
             WITH c, sum(w) AS weight WHERE NOT c.id IN $ids \
             MATCH (d:Document)-[:HAS_CHUNK]->(c) \
             WITH c, d, weight ORDER BY weight DESC, c.id LIMIT $limit \
             {RETURN_CHUNK}"
        ))
        .param("ids", seed_ids.to_vec())
        .param("limit", limit as i64)
        .param("maxdeg", max_degree as i64);
        let mut out = Vec::new();
        for row in self.rows(q).await? {
            let mut c = candidate(&row)?;
            c.via_graph = true;
            out.push(c);
        }
        Ok(out)
    }

    /// Facts extracted from the given chunks, in chunk order.
    pub async fn facts_for(&self, chunk_ids: &[String], limit: usize) -> Result<Vec<Fact>> {
        let q = query(
            "UNWIND range(0, size($ids) - 1) AS i \
             MATCH (a:Entity)-[r:RELATED]->(b:Entity) WHERE r.chunk_id = $ids[i] \
             RETURN a.label AS a, r.type AS r, b.label AS b, r.chunk_id AS c ORDER BY i LIMIT $limit",
        )
        .param("ids", chunk_ids.to_vec())
        .param("limit", limit as i64);
        let mut out: Vec<Fact> = Vec::new();
        for row in self.rows(q).await? {
            let f = Fact {
                source: row.get("a")?,
                relation: row.get("r")?,
                target: row.get("b")?,
                chunk_id: row.get("c")?,
                passage: None,
            };
            if !out.iter().any(|o| o.source == f.source && o.relation == f.relation && o.target == f.target) {
                out.push(f);
            }
        }
        Ok(out)
    }

    /// Existing entities with exactly these keys or with them as an alias: key -> canonical key.
    pub async fn existing_keys(&self, keys: &[String]) -> Result<HashMap<String, String>> {
        if keys.is_empty() {
            return Ok(HashMap::new());
        }
        let q = query(
            "UNWIND $keys AS k \
             OPTIONAL MATCH (e:Entity {name: k}) \
             OPTIONAL MATCH (a:Entity) WHERE e IS NULL AND k IN a.aliases \
             WITH k, coalesce(e, a) AS hit WHERE hit IS NOT NULL \
             RETURN k, head(collect(hit.name)) AS name",
        )
        .param("keys", keys.to_vec());
        let mut out = HashMap::new();
        for row in self.rows(q).await? {
            out.insert(row.get::<String>("k")?, row.get::<String>("name")?);
        }
        Ok(out)
    }

    /// Nearest existing entities by name embedding, `k` per query key.
    pub async fn similar_entities(&self, items: &[(String, Vec<f64>)], k: usize) -> Result<Vec<EntityMatch>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let rows: Vec<HashMap<String, BoltType>> =
            items.iter().map(|(key, emb)| bmap! { "key" => key.as_str(), "emb" => emb.clone() }).collect();
        let q = query(
            "UNWIND $items AS it \
             CALL db.index.vector.queryNodes('entity_embedding', $k, it.emb) YIELD node AS e, score \
             WHERE e.name <> it.key \
             RETURN it.key AS q, e.name AS key, coalesce(e.type, 'OTHER') AS type, score",
        )
        .param("items", rows)
        .param("k", k as i64);
        let mut out = Vec::new();
        for row in self.rows(q).await? {
            out.push(EntityMatch {
                query_key: row.get("q")?,
                key: row.get("key")?,
                kind: row.get("type")?,
                score: row.get("score")?,
            });
        }
        Ok(out)
    }

    pub async fn stats(&self) -> Result<serde_json::Value> {
        let rows = self
            .rows(query(
                "RETURN COUNT { (:Document) } AS docs, COUNT { (:Chunk) } AS chunks, \
                 COUNT { (:Entity) } AS entities, COUNT { ()-[:RELATED]->() } AS relations",
            ))
            .await?;
        let r = rows.first().context("stats returned no row")?;
        Ok(serde_json::json!({
            "documents": r.get::<i64>("docs")?,
            "chunks": r.get::<i64>("chunks")?,
            "entities": r.get::<i64>("entities")?,
            "relations": r.get::<i64>("relations")?,
        }))
    }

    /// Remove everything. Only used by tests and the scale benchmark against throwaway databases.
    pub async fn wipe(&self) -> Result<()> {
        self.graph.run(query("MATCH (n) CALL (n) { DETACH DELETE n } IN TRANSACTIONS OF 5000 ROWS")).await?;
        Ok(())
    }

    /// Drop the vector indexes (tests use small embedding dimensions).
    pub async fn drop_vector_indexes(&self) -> Result<()> {
        for name in ["chunk_embedding", "entity_embedding"] {
            self.graph.run(query(&format!("DROP INDEX {name} IF EXISTS"))).await?;
        }
        Ok(())
    }
}

fn doc_info(r: &Row) -> Result<DocumentInfo> {
    Ok(DocumentInfo { id: r.get("id")?, title: r.get("title")?, chunks: r.get("chunks")? })
}

fn bolt_to_json(b: BoltType) -> serde_json::Value {
    use serde_json::Value;
    match b {
        BoltType::String(s) => Value::String(s.value),
        BoltType::Integer(i) => Value::from(i.value),
        BoltType::Float(f) => Value::from(f.value),
        BoltType::Boolean(x) => Value::Bool(x.value),
        BoltType::List(l) => Value::Array(l.value.into_iter().map(bolt_to_json).collect()),
        BoltType::Map(m) => Value::Object(m.value.into_iter().map(|(k, v)| (k.value, bolt_to_json(v))).collect()),
        _ => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lucene_query_has_no_operators_or_stopwords() {
        assert_eq!(lucene_safe("What is the warranty for \"Pixie\" (AND OR)?"), "warranty OR pixie");
        assert_eq!(lucene_safe("? !"), "");
    }
}
