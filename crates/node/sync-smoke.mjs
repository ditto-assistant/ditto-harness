// Sovereign Memory sync smoke test for @ditto/harness-node.
//
// Exercises the JS surface Ditto Desktop uses, end to end and offline:
//   1. Device keys + signed roster (root enrolls A, A enrolls B), ghost rejection
//   2. sealSyncBatch / openSyncBatch with persisted chain state, SyncChainGap,
//      cross-user AAD rejection, UnknownDevice for a ghost sender
//   3. mergeSyncOps convergence across devices and op orders
//   4. Harness.applySyncOps into two Turso databases that converge
//   5. splitMpcShares / combineMpcShares (2-of-3, 3-of-5, < t refused),
//      HPKE sealMpcShare / openMpcShare, checkSnpReport
//
// Run: node sync-smoke.mjs

import { createHash, randomBytes } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import assert from "node:assert/strict";
import {
  Harness,
  checkSnpReport,
  combineMpcShares,
  deriveNamespaceId,
  generateSyncDeviceKeys,
  mergeSyncOps,
  openMpcShare,
  openSyncBatch,
  sealMpcShare,
  sealSyncBatch,
  signRosterEntry,
  splitMpcShares,
  syncMemoryPairRowId,
  syncSigningPublicKey,
  syncSubjectRowId,
  verifyRosterChain,
} from "./index.js";

const USER = "smoke-user";
const KG = `user_memories_${USER}`;

function expectCode(fn, code) {
  assert.throws(fn, (err) => {
    assert.match(String(err.message), new RegExp(`^${code}\\b`), String(err.message));
    return true;
  });
}

// 1. Roster -------------------------------------------------------------
const rootSeed = randomBytes(32);
const rootPub = syncSigningPublicKey(rootSeed);
const devA = generateSyncDeviceKeys();
const devB = generateSyncDeviceKeys();
const e0 = signRosterEntry({
  userId: USER, action: "ADD", deviceId: devA.deviceId,
  signPublicKey: devA.signPublicKey, kemPublicKey: devA.kemPublicKey,
  epoch: 1, signer: "root", signerKey: rootSeed,
});
const e1 = signRosterEntry({
  userId: USER, prev: e0, action: "ADD", deviceId: devB.deviceId,
  signPublicKey: devB.signPublicKey, kemPublicKey: devB.kemPublicKey,
  epoch: 1, signer: devA.deviceId, signerKey: devA.signingKey,
});
const roster = [e0, e1];
const verified = verifyRosterChain(USER, rootPub, roster);
assert.equal(Object.keys(verified.devices).length, 2);

const ghost = generateSyncDeviceKeys();
const forged = signRosterEntry({
  userId: USER, prev: e1, action: "ADD", deviceId: ghost.deviceId,
  signPublicKey: ghost.signPublicKey, kemPublicKey: ghost.kemPublicKey,
  epoch: 1, signer: "root", signerKey: ghost.signingKey,
});
expectCode(() => verifyRosterChain(USER, rootPub, [...roster, forged]), "RosterInvalid");
expectCode(() => verifyRosterChain(USER, rootPub, [e0], verified.head), "RosterInvalid");
console.log("roster: ok (2 devices, ghost + truncation rejected)");

// 2. Envelopes ------------------------------------------------------------
const metaKey = randomBytes(32);
const namespaceId = deriveNamespaceId(metaKey, KG);
const epochKey = randomBytes(32);
let clock = 1_000;
const hlcFor = (dev) => ({ physicalMs: clock++, logical: 0, deviceId: dev.deviceId });
const pairRecord = (fid, title) => ({
  userId: USER, firestorePairId: fid, kgId: KG, title,
  prompt: `prompt ${title}`, response: `response ${title}`,
  timestamp: "2026-12-01T00:00:00.000000Z",
});

let senderState = null;
const wires = [];
for (let i = 0; i < 3; i += 1) {
  const hlc = hlcFor(devA);
  const res = sealSyncBatch({
    userId: USER, namespaceId, epoch: 1, deviceId: devA.deviceId,
    signingKey: devA.signingKey, epochKey: senderState ? undefined : epochKey,
    chainState: senderState ?? undefined, table: "memory_pairs", hlc,
    ops: [{ op: "memoryPairUpsert", hlc, record: pairRecord(`p${i}`, `t${i}`) }],
  });
  assert.equal(res.seq, i);
  assert.ok(Buffer.isBuffer(res.envelope));
  senderState = res.chainState;
  wires.push(res.envelope);
}

const openArgs = (envelope, chainState) => ({
  envelope, userId: USER, namespaceId, epoch: 1, deviceId: devA.deviceId,
  epochKey: chainState ? undefined : epochKey, chainState: chainState ?? undefined,
  rootPublicKey: rootPub, roster,
});
const first = openSyncBatch(openArgs(wires[0]));
assert.equal(first.seq, 0);
assert.equal(first.ops[0].record.firestorePairId, "p0");
// Relay drops seq 1.
expectCode(() => openSyncBatch(openArgs(wires[2], first.chainState)), "SyncChainGap");
const second = openSyncBatch(openArgs(wires[1], first.chainState));
const third = openSyncBatch(openArgs(wires[2], second.chainState));
assert.equal(third.seq, 2);
// Cross-user: the same envelope opened under another user's (valid) roster
// is refused before any key is used.
const otherRoster = [signRosterEntry({
  userId: "other-user", action: "ADD", deviceId: devA.deviceId,
  signPublicKey: devA.signPublicKey, kemPublicKey: devA.kemPublicKey,
  epoch: 1, signer: "root", signerKey: rootSeed,
})];
expectCode(
  () => openSyncBatch({ ...openArgs(wires[0]), userId: "other-user", roster: otherRoster }),
  "ContextMismatch",
);
expectCode(
  () => openSyncBatch({ ...openArgs(wires[0]), namespaceId: deriveNamespaceId(metaKey, "other-kg") }),
  "ContextMismatch",
);
// Ghost sender (not in roster).
const ghostSeal = sealSyncBatch({
  userId: USER, namespaceId, epoch: 1, deviceId: ghost.deviceId, signingKey: ghost.signingKey,
  epochKey, table: "memory_pairs", hlc: hlcFor(ghost),
  ops: [{ op: "memoryPairUpsert", hlc: hlcFor(ghost), record: pairRecord("evil", "evil") }],
});
expectCode(
  () => openSyncBatch({ ...openArgs(ghostSeal.envelope), deviceId: ghost.deviceId }),
  "UnknownDevice",
);
console.log("envelopes: ok (3 sealed/opened, gap + namespace + ghost rejected)");

// 3 + 4. CRDT merge and Turso apply -----------------------------------------
const opsA = [
  { op: "memoryPairUpsert", hlc: hlcFor(devA), record: pairRecord("m1", "from-a") },
  { op: "subjectUpsert", hlc: hlcFor(devA), record: { userId: USER, kgId: KG, subjectText: "Rust", descriptionText: "a" } },
  { op: "linkAdd", hlc: hlcFor(devA), link: { userId: USER, kgId: KG, subjectText: "Rust", firestorePairId: "m1" } },
];
const opsB = [
  { op: "memoryPairUpsert", hlc: hlcFor(devB), record: pairRecord("m1", "from-b-later") },
  { op: "subjectUpsert", hlc: hlcFor(devB), record: { userId: USER, kgId: KG, subjectText: "rust", descriptionText: "b" } },
];
const ab = mergeSyncOps(undefined, [...opsA, ...opsB]);
const ba = mergeSyncOps(mergeSyncOps(undefined, opsB).state, [...opsA].reverse());
assert.deepEqual(ab.view, ba.view);
assert.equal(ab.view.memoryPairs[0].title, "from-b-later");
assert.equal(ab.view.subjects.length, 1);
assert.equal(ab.view.links.length, 1);

const dir = mkdtempSync(join(tmpdir(), "harness-sync-smoke-"));
try {
  const h1 = await Harness.open(join(dir, "a.db"), { embedder: "hash" });
  const h2 = await Harness.open(join(dir, "b.db"), { embedder: "hash" });
  await h1.applySyncOps([...opsA, ...opsB]);
  for (const op of [...opsB, ...opsA].reverse()) await h2.applySyncOps([op]);
  const replay = await h2.applySyncOps([...opsA, ...opsB]);
  assert.equal(replay.applied, 0);
  const s1 = await h1.status(USER);
  const s2 = await h2.status(USER);
  assert.equal(s1.memoryPairs, 1);
  assert.equal(s1.subjects, 1);
  assert.equal(s1.subjectLinks, 1);
  assert.deepEqual(
    [s2.memoryPairs, s2.subjects, s2.subjectLinks],
    [s1.memoryPairs, s1.subjects, s1.subjectLinks],
  );
  const rows = await h1.syncStateRows(USER);
  assert.ok(rows.length >= 3 && rows.every((r) => r.tableName !== "retrieval_events"));
  assert.match(syncMemoryPairRowId(USER, "m1"), /^[0-9a-f-]{36}$/);
  assert.equal(syncSubjectRowId(USER, KG, " RUST "), syncSubjectRowId(USER, KG, "rust"));
  console.log("crdt + turso: ok (two databases converged, replay idempotent)");
} finally {
  rmSync(dir, { recursive: true, force: true });
}

// 5. Shamir + HPKE ----------------------------------------------------------
const secret = randomBytes(32);
for (const [t, n] of [[2, 3], [3, 5]]) {
  const shares = splitMpcShares(secret, t, n);
  assert.equal(shares.length, n);
  assert.ok(combineMpcShares(shares.slice(n - t)).equals(secret));
  assert.ok(combineMpcShares(shares).equals(secret));
  expectCode(() => combineMpcShares(shares.slice(0, t - 1)), "InvalidArgument");
}
const brokers = [0, 1, 2].map(() => generateSyncDeviceKeys());
const shares = splitMpcShares(secret, 2, 3);
const ctx = (i) => ({ userId: USER, purpose: "lfrk-recovery-v1", brokerId: `broker-${i}` });
const sealed = shares.map((s, i) => sealMpcShare(s, brokers[i].kemPublicKey, ctx(i)));
const reopened = [1, 2].map((i) => openMpcShare(sealed[i], brokers[i].kemPrivateKey, ctx(i)));
assert.ok(combineMpcShares(reopened).equals(secret));
expectCode(() => openMpcShare(sealed[0], brokers[1].kemPrivateKey, ctx(0)), "AeadFailure");

const report = Buffer.alloc(0x4a0);
report.writeUInt32LE(3, 0);
const measurement = randomBytes(48);
measurement.copy(report, 0x90);
createHash("sha256")
  .update(Buffer.concat([Buffer.from("ditto-mpc-broker-v1"), Buffer.from([0]), brokers[0].kemPublicKey]))
  .digest()
  .copy(report, 0x50);
assert.ok(checkSnpReport(report, [measurement], brokers[0].kemPublicKey).measurement.equals(measurement));
expectCode(() => checkSnpReport(report, [randomBytes(48)], brokers[0].kemPublicKey), "AttestationRejected");
console.log("mpc: ok (2-of-3, 3-of-5, < t refused, HPKE broker isolation, SNP binding)");

console.log("sync smoke: all checks passed");
