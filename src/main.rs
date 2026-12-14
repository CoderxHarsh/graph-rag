use graph_rag::{api, config::Config, rag::Rag};
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};
use std::sync::Arc;
use tokio::sync::Semaphore;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cfg = Config::from_env()?;
    if cfg.api_key.is_none() && !cfg.bind_addr.starts_with("127.0.0.1") && !cfg.bind_addr.starts_with("localhost") {
        tracing::warn!(addr = %cfg.bind_addr, "listening on a non-local address without API_KEY");
    }
    let metrics = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Suffix("seconds".into()),
            &[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0],
        )?
        .install_recorder()?;

    let addr = cfg.bind_addr.clone();
    let slots = cfg.max_concurrent_queries;
    let rag = Rag::new(cfg).await?;
    let state = Arc::new(api::AppState { rag, metrics: Some(metrics), query_slots: Semaphore::new(slots) });

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("listening on http://{addr}");
    axum::serve(listener, api::router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutting down");
        })
        .await?;
    Ok(())
}
