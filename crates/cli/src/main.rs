// SPDX-License-Identifier: MIT
//! ditto-harness CLI: seed/dream/search/subjects/chat against a local Turso
//! database with Ollama / OpenRouter / vLLM model providers.
//!
//! Each subcommand dispatches to its handler under `commands/`.

mod commands;

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Model provider selector for `--provider`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Provider {
    /// Local Ollama server (default base URL http://localhost:11434).
    Ollama,
    /// OpenRouter (requires OPENROUTER_API_KEY).
    Openrouter,
    /// OpenAI-compatible vLLM server (requires --base-url).
    Vllm,
}

/// Flags shared by every subcommand.
#[derive(Debug, Clone, Args)]
pub struct Common {
    /// Path to the Turso/SQLite database file (created if missing).
    #[arg(long, global = true, default_value = "ditto-harness.db")]
    pub db: String,

    /// User id that owns the memories.
    #[arg(long, global = true, default_value = "local")]
    pub user: String,

    /// Chat model provider.
    #[arg(long, global = true, value_enum, default_value_t = Provider::Ollama)]
    pub provider: Provider,

    /// Chat model name (provider default when omitted, e.g. gemma3:4b on
    /// Ollama).
    #[arg(long, global = true)]
    pub model: Option<String>,

    /// Base URL override for the provider endpoint.
    #[arg(long, global = true)]
    pub base_url: Option<String>,

    /// Path to a validated SN118 LocalModelManifest JSON file (context_packet,
    /// reranker, or extractor) wired into memory retrieval.
    #[arg(long, global = true)]
    pub context_manifest: Option<PathBuf>,

    /// Local runtime base URL override for `--context-manifest`.
    #[arg(long, global = true)]
    pub context_base_url: Option<String>,

    /// Local artifact file path to SHA-256 verify for `--context-manifest`.
    #[arg(long, global = true)]
    pub context_artifact: Option<PathBuf>,
}

#[derive(Debug, Parser)]
#[command(
    name = "ditto-harness",
    version,
    about = "Ditto agent memory harness: store, search, and chat over memories"
)]
struct Cli {
    #[command(flatten)]
    common: Common,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Seed memories into the database from a JSON file (or built-in sample
    /// data when omitted).
    Seed {
        /// JSON file of memories to ingest.
        #[arg(long)]
        file: Option<PathBuf>,
    },
    /// Run the dream pipeline (subject extraction/consolidation) for the
    /// user.
    Dream,
    /// Vector-search memories.
    Search {
        /// Search query text.
        #[arg(long)]
        query: String,
        /// Max results.
        #[arg(long, default_value_t = 8)]
        top_k: usize,
    },
    /// Search the user's subject graph.
    Subjects {
        /// Search query text.
        #[arg(long)]
        query: String,
        /// Max results.
        #[arg(long, default_value_t = 8)]
        top_k: usize,
    },
    /// Run a single chat turn through the agent loop with memory tools.
    Chat {
        /// User message.
        #[arg(long)]
        message: String,
    },
    /// Validate and inspect SN118 local open-weight model manifests.
    Model {
        #[command(subcommand)]
        action: ModelCommand,
    },
}

#[derive(Debug, Subcommand)]
enum ModelCommand {
    /// Validate a LocalModelManifest JSON file and optionally verify its
    /// artifact SHA-256 digest.
    Validate {
        /// Path to the LocalModelManifest JSON file.
        #[arg(long)]
        manifest: PathBuf,
        /// Optional path to the local weights file for SHA-256 verification.
        #[arg(long)]
        artifact: Option<PathBuf>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Validate and resolve a LocalModelManifest into its local server runtime
    /// configuration (Ollama or OpenAI-compatible).
    Inspect {
        /// Path to the LocalModelManifest JSON file.
        #[arg(long)]
        manifest: PathBuf,
        /// Optional local runtime base URL override.
        #[arg(long)]
        base_url: Option<String>,
        /// Optional path to the local weights file for SHA-256 verification.
        #[arg(long)]
        artifact: Option<PathBuf>,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Surface harness tracing diagnostics (e.g. dream partial failures) on
    // stderr. Default filter is `warn`; RUST_LOG overrides it.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();
    let cli = Cli::parse();
    match cli.command {
        Command::Seed { file } => commands::seed::run(&cli.common, file.as_deref()).await,
        Command::Dream => commands::dream::run(&cli.common).await,
        Command::Search { query, top_k } => commands::search::run(&cli.common, &query, top_k).await,
        Command::Subjects { query, top_k } => {
            commands::subjects::run(&cli.common, &query, top_k).await
        }
        Command::Chat { message } => commands::chat::run(&cli.common, &message).await,
        Command::Model { action } => match action {
            ModelCommand::Validate {
                manifest,
                artifact,
                json,
            } => commands::model::validate(&manifest, artifact.as_deref(), json),
            ModelCommand::Inspect {
                manifest,
                base_url,
                artifact,
                json,
            } => {
                commands::model::inspect(&manifest, base_url.as_deref(), artifact.as_deref(), json)
            }
        },
    }
}
