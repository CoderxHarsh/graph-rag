//! Graph RAG: retrieval-augmented question answering over a Neo4j knowledge graph.
//!
//! Pipeline: chunk -> embed -> extract entities/relations -> resolve entities -> store
//! (ingest); hybrid retrieval -> graph expansion -> re-rank -> relevance gate ->
//! generate with citations -> claim verification (query). See README.md.

pub mod api;
pub mod chunker;
pub mod config;
pub mod entity;
pub mod error;
pub mod graph;
pub mod llm;
pub mod pdf;
pub mod rag;
pub mod rerank;
pub mod verify;
