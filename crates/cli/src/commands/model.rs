// SPDX-License-Identifier: MIT
//! `model` subcommands: validate and inspect SN118 local open-weight model
//! manifests (`LocalModelManifest`) and verify artifact SHA-256 digests.

use std::path::Path;

use anyhow::Context;
use serde::Serialize;

use ditto_harness::local_models::{
    ArtifactVerification, LocalModelManifest, LocalModelResolver, LocalRuntimeBackend,
    LocalRuntimeOptions,
};

#[derive(Serialize)]
struct ValidateOutput {
    valid: bool,
    manifest_path: String,
    model_id: String,
    sn118_epoch: u64,
    hf_repo: String,
    revision: String,
    role: String,
    format: String,
    license: String,
    quantization: String,
    context_window: u32,
    memory_mb_estimate: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact: Option<ArtifactVerification>,
}

#[derive(Serialize)]
struct InspectOutput {
    manifest: LocalModelManifest,
    backend: LocalRuntimeBackend,
    timeout_ms: u64,
    budget_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    artifact: Option<ArtifactVerification>,
}

/// Validates a `LocalModelManifest` JSON file and optionally verifies the
/// artifact file's SHA-256 checksum.
pub fn validate(
    manifest_path: &Path,
    artifact_path: Option<&Path>,
    json_output: bool,
) -> anyhow::Result<()> {
    let manifest = LocalModelManifest::load(manifest_path)
        .with_context(|| format!("validate manifest {}", manifest_path.display()))?;

    let effective_artifact = artifact_path.map(Path::to_path_buf).or_else(|| {
        manifest
            .runtime
            .as_ref()
            .and_then(|rt| rt.artifact_path.as_ref())
            .map(|raw| {
                let p = std::path::PathBuf::from(raw);
                if p.is_relative() {
                    if let Some(parent) = manifest_path.parent() {
                        return parent.join(p);
                    }
                }
                p
            })
    });

    let artifact = match effective_artifact {
        Some(path) => Some(
            manifest
                .verify_artifact_file(&path)
                .with_context(|| format!("verify artifact {}", path.display()))?,
        ),
        None => None,
    };

    let output = ValidateOutput {
        valid: true,
        manifest_path: manifest_path.display().to_string(),
        model_id: manifest.model_id.clone(),
        sn118_epoch: manifest.sn118_epoch,
        hf_repo: manifest.hf_repo.clone(),
        revision: manifest.revision.clone(),
        role: manifest.role.to_string(),
        format: manifest.format.to_string(),
        license: manifest
            .canonical_license()
            .unwrap_or(&manifest.license)
            .to_string(),
        quantization: manifest.quantization.clone(),
        context_window: manifest.context_window,
        memory_mb_estimate: manifest.memory_mb_estimate,
        artifact,
    };

    if json_output {
        println!("{}", serde_json::to_string_pretty(&output)?);
    } else {
        println!(
            "OK {} (epoch {}, role={}, format={}, quant={}, license={}, ctx={}, mem={} MiB)",
            output.model_id,
            output.sn118_epoch,
            output.role,
            output.format,
            output.quantization,
            output.license,
            output.context_window,
            output.memory_mb_estimate,
        );
        println!("  source: {}@{}", output.hf_repo, output.revision);
        if let Some(a) = &output.artifact {
            println!(
                "  artifact verified: {} ({} bytes, sha256={})",
                a.path, a.bytes, a.actual_sha256
            );
        }
    }
    Ok(())
}

/// Validates and resolves a `LocalModelManifest` into its concrete local
/// runtime endpoint (Ollama or OpenAI-compatible server).
pub fn inspect(
    manifest_path: &Path,
    base_url: Option<&str>,
    artifact_path: Option<&Path>,
    json_output: bool,
) -> anyhow::Result<()> {
    let resolved = LocalModelResolver::resolve_from_file(
        manifest_path,
        LocalRuntimeOptions {
            base_url: base_url.map(str::to_string),
            artifact_path: artifact_path.map(Path::to_path_buf),
            ..LocalRuntimeOptions::default()
        },
    )
    .with_context(|| format!("resolve manifest {}", manifest_path.display()))?;

    let output = InspectOutput {
        manifest: resolved.manifest,
        backend: resolved.backend,
        timeout_ms: resolved.timeout.as_millis() as u64,
        budget_tokens: resolved.budget_tokens,
        artifact: resolved.verified_artifact,
    };

    if json_output {
        println!("{}", serde_json::to_string_pretty(&output)?);
    } else {
        println!(
            "model: {} (epoch {}, role={}, format={})",
            output.manifest.model_id,
            output.manifest.sn118_epoch,
            output.manifest.role,
            output.manifest.format
        );
        match &output.backend {
            LocalRuntimeBackend::Ollama { base_url, model } => {
                println!("  runtime: ollama @ {base_url} (model={model})");
            }
            LocalRuntimeBackend::OpenAiCompatible {
                base_url, model, ..
            } => {
                println!("  runtime: openai_compatible @ {base_url} (model={model})");
            }
        }
        println!(
            "  budget_tokens: {}  timeout_ms: {}  license: {}",
            output.budget_tokens, output.timeout_ms, output.manifest.license
        );
        if let Some(a) = &output.artifact {
            println!("  artifact verified: {} ({} bytes)", a.path, a.bytes);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ditto_harness::local_models::{sha256_bytes, LOCAL_MODEL_MANIFEST_SCHEMA_V1};
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn write_manifest_file(value: &serde_json::Value) -> NamedTempFile {
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(serde_json::to_string_pretty(value).unwrap().as_bytes())
            .unwrap();
        file.flush().unwrap();
        file
    }

    #[test]
    fn cli_validate_and_inspect_accept_valid_manifest_with_verified_artifact() {
        let mut artifact = NamedTempFile::new().unwrap();
        let bytes = b"test-sn118-weights";
        artifact.write_all(bytes).unwrap();
        artifact.flush().unwrap();

        let manifest = serde_json::json!({
            "schema_version": LOCAL_MODEL_MANIFEST_SCHEMA_V1,
            "model_id": "ditto-sn118/cpm-qwen3.5-0.8b-e14-q8",
            "sn118_epoch": 14,
            "hf_repo": "heyditto/sn118-cpm-qwen3.5-0.8b-e14",
            "revision": "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0d",
            "role": "context_packet",
            "format": "gguf",
            "sha256": sha256_bytes(bytes),
            "quantization": "Q8_0",
            "context_window": 16384,
            "memory_mb_estimate": 1400,
            "license": "Apache-2.0"
        });
        let manifest_file = write_manifest_file(&manifest);

        validate(manifest_file.path(), Some(artifact.path()), true).expect("validate passes");
        inspect(
            manifest_file.path(),
            Some("http://127.0.0.1:8080/v1"),
            Some(artifact.path()),
            true,
        )
        .expect("inspect passes");
    }

    #[test]
    fn cli_validate_rejects_bad_license_and_checksum_mismatch() {
        let mut artifact = NamedTempFile::new().unwrap();
        artifact.write_all(b"real-bytes").unwrap();
        artifact.flush().unwrap();

        let bad_license = serde_json::json!({
            "schema_version": LOCAL_MODEL_MANIFEST_SCHEMA_V1,
            "model_id": "ditto-sn118/bad-license",
            "sn118_epoch": 14,
            "hf_repo": "heyditto/bad-license",
            "revision": "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0d",
            "role": "context_packet",
            "format": "gguf",
            "sha256": sha256_bytes(b"real-bytes"),
            "quantization": "Q8_0",
            "context_window": 16384,
            "memory_mb_estimate": 1400,
            "license": "AGPL-3.0"
        });
        let f1 = write_manifest_file(&bad_license);
        assert!(validate(f1.path(), None, false).is_err());

        let bad_sha = serde_json::json!({
            "schema_version": LOCAL_MODEL_MANIFEST_SCHEMA_V1,
            "model_id": "ditto-sn118/bad-sha",
            "sn118_epoch": 14,
            "hf_repo": "heyditto/bad-sha",
            "revision": "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0d",
            "role": "context_packet",
            "format": "gguf",
            "sha256": "0".repeat(64),
            "quantization": "Q8_0",
            "context_window": 16384,
            "memory_mb_estimate": 1400,
            "license": "MIT"
        });
        let f2 = write_manifest_file(&bad_sha);
        assert!(validate(f2.path(), Some(artifact.path()), false).is_err());
    }
}
