// Smoke & integration test for @ditto/harness-node.
//
// Exercises:
//   1. Opening a Turso DB at an explicit nested path (auto-creates parent dir)
//   2. Seeding & upserting personal memories and channel messages
//   3. Vector search, composite V2 search, subject search, status(), and prepare()
//   4. OpenAI-compatible embeddings ("openai-compatible") against an in-process stub
//   5. Local completion / extraction turns via run() against an in-process
//      OpenAI-compatible /v1/chat/completions stub
//
// Run: node smoke.mjs

import { createHash } from "node:crypto";
import { createServer } from "node:http";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from "node:assert/strict";
import {
  Harness,
  allowedOpenWeightLicenses,
  harnessVersion,
  loadLocalModelManifest,
  validateLocalModelManifest,
  verifyLocalModelArtifact,
} from "./index.js";

const OLLAMA_BASE_URL = process.env.OLLAMA_BASE_URL ?? "http://localhost:11434";
const EMBED_MODEL = "embeddinggemma";
const EMBED_DIMS = 768;

/** Returns true when Ollama is reachable and has the embedding model pulled. */
async function ollamaAvailable() {
  try {
    const res = await fetch(`${OLLAMA_BASE_URL}/api/tags`, {
      signal: AbortSignal.timeout(1500),
    });
    if (!res.ok) return false;
    const body = await res.json();
    return (body.models ?? []).some((m) => (m.name ?? "").startsWith(EMBED_MODEL));
  } catch {
    return false;
  }
}

function deterministicVec(text) {
  const vec = new Array(EMBED_DIMS).fill(0);
  for (const token of String(text).toLowerCase().split(/\s+/).filter(Boolean)) {
    let h = 2166136261;
    for (let i = 0; i < token.length; i += 1) {
      h ^= token.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    vec[Math.abs(h) % EMBED_DIMS] += 1;
  }
  const norm = Math.sqrt(vec.reduce((sum, v) => sum + v * v, 0));
  if (norm === 0) {
    vec[0] = 1;
    return vec;
  }
  return vec.map((v) => v / norm);
}

async function startLocalOpenAiStub() {
  const seen = { embedRequests: [], chatRequests: [] };
  const server = createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const bodyText = Buffer.concat(chunks).toString("utf8");
    const body = bodyText ? JSON.parse(bodyText) : {};

    if (req.url === "/v1/embeddings" && req.method === "POST") {
      seen.embedRequests.push({ auth: req.headers.authorization || "", body });
      const inputs = Array.isArray(body.input) ? body.input : [String(body.input ?? "")];
      const payload = {
        object: "list",
        data: inputs.map((text, index) => ({
          object: "embedding",
          index,
          embedding: deterministicVec(text),
        })),
        usage: { prompt_tokens: inputs.length * 4, total_tokens: inputs.length * 4 },
      };
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(payload));
      return;
    }

    if (req.url === "/v1/chat/completions" && req.method === "POST") {
      seen.chatRequests.push({ auth: req.headers.authorization || "", body });
      const msgText = (m) =>
        typeof m?.content === "string"
          ? m.content
          : Array.isArray(m?.content)
            ? m.content.map((part) => part?.text || "").join("\n")
            : "";
      const lastUser = [...(body.messages ?? [])].reverse().find((m) => m.role === "user");
      const hasSystem = (body.messages ?? []).some(
        (m) => m.role === "system" && msgText(m).includes("concise extractor")
      );
      const reply = hasSystem
        ? `EXTRACTED:${msgText(lastUser).slice(0, 40)}`
        : `LOCAL_OK:${msgText(lastUser).slice(0, 40)}`;
      const payload = {
        id: "chatcmpl-local-smoke",
        object: "chat.completion",
        created: Math.floor(Date.now() / 1000),
        model: body.model || "local-model",
        choices: [
          {
            index: 0,
            finish_reason: "stop",
            message: { role: "assistant", content: reply },
          },
        ],
        usage: { prompt_tokens: 18, completion_tokens: 9, total_tokens: 27 },
      };
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify(payload));
      return;
    }

    res.writeHead(404, { "content-type": "application/json" });
    res.end(JSON.stringify({ error: `unexpected route ${req.method} ${req.url}` }));
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  return {
    baseUrl: `http://127.0.0.1:${port}/v1`,
    seen,
    close: () =>
      new Promise((resolve) => {
        server.close(resolve);
        server.closeAllConnections?.();
      }),
  };
}

const dir = mkdtempSync(join(tmpdir(), "ditto-harness-node-smoke-"));
const dbPath = join(dir, "nested", "smoke.db");
const compatDbPath = join(dir, "compat", "smoke-compat.db");
let failed = false;
let stub = null;

try {
  console.log(`harness version: ${harnessVersion()}`);

  const useOllama = await ollamaAvailable();
  const embedder = useOllama ? "ollama" : "hash";
  console.log(
    `embedder: ${embedder}${useOllama ? ` (${EMBED_MODEL} @ ${OLLAMA_BASE_URL})` : " (offline stub)"}`
  );

  const harness = await Harness.open(dbPath, {
    ollamaBaseUrl: OLLAMA_BASE_URL,
    embedder,
  });

  const uid = "smoke-user";
  await harness.seedUser(uid);

  const saved1 = await harness.saveMemory({
    userId: uid,
    id: "smoke-pair-001",
    prompt:
      "I'm planning a three-day hiking trip around Mount Rainier in September with my sister.",
    response:
      "Late September is perfect for Rainier: golden larches and fewer crowds. The Spray Park to Mowich Lake loop fits three days well.",
    summary: "Planned a 3-day September Mount Rainier hiking trip with sister.",
    sessionId: "personal",
    daysAgo: 5,
    subjects: [
      {
        text: "Mount Rainier trip",
        description: "3-day September hiking trip with sister",
        key: true,
      },
    ],
  });
  assert.equal(saved1.id, "smoke-pair-001", "saveMemory must echo the stable pair id");
  assert.equal(saved1.userId, uid);
  console.log(`saved memory 1: ${saved1.id} (${saved1.title || saved1.summary})`);

  // Upsert a channel message using stable id + source + sourceContext.
  const savedChannel = await harness.saveMemory({
    userId: uid,
    id: "discord:ch-ops:msg-42",
    prompt: "On-call handoff in #ops: rotating the Mac Mini inference box to mlx-qwen3.",
    response: "Confirmed mlx-qwen3 is serving on 127.0.0.1:8080/v1 with low latency.",
    summary: "Discord #ops handoff noting Mac Mini mlx-qwen3 local endpoint.",
    sessionId: "discord:ch-ops",
    source: "channel:discord",
    sourceContext: "ch-ops",
    daysAgo: 1,
    subjects: [
      {
        text: "Mac Mini local inference",
        description: "Local mlx-qwen3 server on Mac Mini",
        key: true,
      },
    ],
  });
  assert.equal(savedChannel.id, "discord:ch-ops:msg-42");

  const saved2 = await harness.saveMemory({
    userId: uid,
    id: "smoke-pair-002",
    prompt: "My sourdough starter Ferris is bubbling. What's the feeding schedule?",
    response:
      "Feed Ferris 1:1:1 starter to flour to water by weight once a day at room temperature.",
    summary: "Sourdough starter feeding schedule for Ferris.",
    sessionId: "personal",
    daysAgo: 2,
    subjects: [
      { text: "sourdough baking", description: "Sourdough hobby; starter named Ferris", key: true },
    ],
  });
  assert.equal(saved2.id, "smoke-pair-002");
  console.log(`saved memory 2: ${saved2.id} (${saved2.title || saved2.summary})`);

  // status() reports live Turso row counts.
  const status = await harness.status(uid);
  assert.equal(status.dbPath, dbPath);
  assert.equal(status.embedder, embedder);
  assert.equal(status.mlpLoaded, false);
  assert.equal(status.memoryPairs, 3);
  assert.equal(status.subjects, 3);
  assert.equal(status.subjectLinks, 3);
  console.log(`status ok: ${status.memoryPairs} pairs, ${status.subjects} subjects`);

  // searchMemories must surface the hiking memory for a hiking query.
  const hikingHits = await harness.searchMemories(
    uid,
    "hiking trip around Mount Rainier in September",
    { minSimilarity: 0.05 }
  );
  assert.ok(hikingHits.length >= 1, "searchMemories returned no results");
  assert.ok(
    hikingHits.some((m) => m.id === "smoke-pair-001"),
    `expected smoke-pair-001 in results, got: ${hikingHits.map((m) => m.id).join(", ")}`
  );
  console.log(
    `searchMemories ok: ${hikingHits.length} hit(s), top = ${hikingHits[0].id} (similarity ${hikingHits[0].similarity?.toFixed(3)})`
  );

  // searchCompositeMemories runs V2 composite retrieval and returns metadata.
  const composite = await harness.searchCompositeMemories(
    uid,
    "Mac Mini mlx-qwen3 local endpoint",
    { limit: 5, variant: "v2" }
  );
  assert.ok(Array.isArray(composite.memories) && composite.memories.length >= 1);
  assert.equal(composite.memories[0].id, "discord:ch-ops:msg-42");
  assert.ok(composite.metadata, "composite search must return retrieval metadata");
  console.log(
    `searchCompositeMemories ok: top = ${composite.memories[0].id} (composite ${composite.memories[0].compositeScore?.toFixed(3)})`
  );

  // Subject search must surface the seeded subject graph.
  const subjects = await harness.searchSubjects(uid, "sourdough starter baking");
  assert.ok(
    subjects.some((s) => s.text === "sourdough baking"),
    `expected "sourdough baking" subject, got: ${subjects.map((s) => s.text).join(", ")}`
  );
  console.log(`searchSubjects ok: ${subjects.map((s) => s.text).join(", ")}`);

  // prepare() builds memory-augmented messages without calling any model.
  const prepared = await harness.prepare(uid, "Mount Rainier hiking trip", {
    systemPrompt: "You are a private local assistant.",
    useComposite: true,
    variant: "v2",
    longTermLimit: 3,
    includeMemoryTools: true,
  });
  assert.ok(Array.isArray(prepared.messages) && prepared.messages.length >= 2);
  assert.ok(Array.isArray(prepared.tools) && prepared.tools.length >= 1);
  console.log(`prepare ok: ${prepared.messages.length} messages, ${prepared.tools.length} tools`);

  // Exercise OpenAI-compatible embeddings + local completion/extraction via run().
  stub = await startLocalOpenAiStub();
  const compatHarness = await Harness.open(compatDbPath, {
    embedder: "openai-compatible",
    embedBaseUrl: stub.baseUrl,
    embedModel: "local-embed-768",
    embedApiKey: "test-local-key",
    embedSendDimensions: true,
  });
  await compatHarness.seedUser(uid);
  await compatHarness.saveMemory({
    userId: uid,
    id: "compat-001",
    prompt: "Private quarterly budget notes live only on my Mac Mini.",
    response: "Stored locally in Turso without cloud upload.",
    summary: "Private budget note on Mac Mini.",
    source: "desktop-local",
  });
  assert.ok(stub.seen.embedRequests.length >= 1, "openai-compatible embedder must hit /v1/embeddings");
  assert.equal(stub.seen.embedRequests[0].auth, "Bearer test-local-key");
  assert.equal(stub.seen.embedRequests[0].body.dimensions, EMBED_DIMS);

  const compatSearch = await compatHarness.searchCompositeMemories(
    uid,
    "quarterly budget Mac Mini",
    { limit: 3, variant: "v2" }
  );
  assert.equal(compatSearch.memories[0].id, "compat-001");

  const runResult = await compatHarness.run(uid, "Summarize my quarterly budget note", {
    provider: "openai-compatible",
    baseUrl: stub.baseUrl,
    model: "mlx-community/Qwen3-8B-4bit",
    systemPrompt: "You are a concise extractor.",
    includeMemoryTools: false,
    saveMemory: false,
    maxTurns: 1,
    maxTokens: 256,
    temperature: 0.2,
  });
  assert.match(runResult.response, /^EXTRACTED:Summarize my quarterly budget note/);
  assert.equal(runResult.savedMemoryId, undefined);
  assert.equal(runResult.totalTokens, 27);
  assert.equal(stub.seen.chatRequests.length, 1);
  assert.equal(stub.seen.chatRequests[0].body.model, "mlx-community/Qwen3-8B-4bit");
  console.log(`openai-compatible embed + run ok: "${runResult.response}"`);

  // Local model manifest validation, license allowlist, loading, and SHA-256 verification.
  const licenses = allowedOpenWeightLicenses();
  assert.ok(licenses.includes("Apache-2.0") && licenses.includes("MIT"));

  const artifactPath = join(dir, "cpm-q8.gguf");
  const artifactBytes = Buffer.from("sn118-cpm-q8-smoke-weights");
  writeFileSync(artifactPath, artifactBytes);
  const artifactSha = createHash("sha256").update(artifactBytes).digest("hex");

  const validManifest = {
    schema_version: "ditto-local-model-manifest-v1",
    model_id: "ditto-sn118/cpm-qwen3.5-0.8b-e14-q8",
    sn118_epoch: 14,
    hf_repo: "heyditto/sn118-cpm-qwen3.5-0.8b-e14",
    revision: "2fc06364715b9c0f3f7b0a5e8c2d9a1e4b6f8c0d",
    role: "context_packet",
    format: "gguf",
    sha256: artifactSha,
    quantization: "Q8_0",
    context_window: 16384,
    memory_mb_estimate: 1400,
    license: "Apache-2.0",
  };

  const okReport = validateLocalModelManifest(JSON.stringify(validManifest));
  assert.equal(okReport.valid, true, `unexpected errors: ${okReport.errors.join("; ")}`);

  const badLicense = validateLocalModelManifest(
    JSON.stringify({ ...validManifest, license: "AGPL-3.0" })
  );
  assert.equal(badLicense.valid, false, "AGPL-3.0 must be rejected");
  assert.ok(badLicense.errors.some((e) => e.includes("allowlist")));

  const badRev = validateLocalModelManifest(
    JSON.stringify({ ...validManifest, revision: "main" })
  );
  assert.equal(badRev.valid, false, "branch revision must be rejected");

  const manifestPath = join(dir, "manifest.json");
  writeFileSync(manifestPath, JSON.stringify(validManifest, null, 2));
  const loaded = await loadLocalModelManifest(manifestPath, artifactPath);
  assert.equal(loaded.model_id, validManifest.model_id);

  const verified = await verifyLocalModelArtifact(manifestPath, artifactPath);
  assert.equal(verified.verified, true);
  assert.equal(verified.actualSha256, artifactSha);

  // Tampered weights must fail SHA-256 verification.
  const tamperedPath = join(dir, "tampered.gguf");
  writeFileSync(tamperedPath, Buffer.from("tampered-bytes"));
  await assert.rejects(
    () => verifyLocalModelArtifact(manifestPath, tamperedPath),
    /SHA-256 mismatch/
  );

  // Opening a Harness with a validated context-packet manifest wires it with zero code changes.
  const manifestDbPath = join(dir, "manifest-wired.db");
  const wired = await Harness.open(manifestDbPath, {
    embedder: "hash",
    contextModelManifestPath: manifestPath,
    contextModelArtifactPath: artifactPath,
    contextModelBaseUrl: "http://127.0.0.1:8080/v1",
  });
  await wired.seedUser("manifest-user");
  console.log(`local model manifest & SHA-256 verification ok: ${loaded.model_id}`);

  console.log("smoke test passed");
} catch (err) {
  failed = true;
  console.error("smoke test FAILED:", err);
} finally {
  if (stub) await stub.close().catch(() => {});
  rmSync(dir, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
