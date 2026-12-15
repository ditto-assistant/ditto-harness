// SPDX-License-Identifier: MIT
//! Applies [`SyncOp`]s to the local Turso database.
//!
//! The base tables (`memory_pairs`, `subjects`, `subject_memory_pair_links`)
//! keep their schema and the harness's queries are untouched. Merge metadata
//! lives in the sibling `_sync_state` table, one row per synced row, with the
//! same LWW rules as [`super::crdt`]:
//!
//! - An upsert/add wins iff its HLC exceeds the stored `hlc` (same HLC: the
//!   higher `value_digest` wins). A remove raises `deleted_at_hlc`.
//! - The base row exists iff `hlc > deleted_at_hlc`.
//! - A link row is materialized iff its state is visible and both endpoints
//!   exist locally; links that arrive before their endpoints wait in
//!   `_sync_state` and materialize when the endpoints land.
//!
//! Local writes participate in sync only when they are made through
//! [`Db::apply_sync_ops`] (tick the device clock, build the op, apply it
//! locally, then seal it into an envelope). Rows written through the plain
//! harness API carry no sync state and lose to any remote op.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::crdt::{value_digest, LinkKey, SyncOp};
use super::hlc::Hlc;
use super::ids::{memory_pair_row_id, subject_row_id};
use super::{to_hex, SyncTable};
use crate::db::{
    embedding_or_null, format_timestamp, get_opt_text, get_text, resolve_subject_id, Db,
};
use crate::types::{Error, Result};

/// Current `_sync_state.schema_ver`.
pub const SYNC_SCHEMA_VERSION: i64 = 1;

/// Outcome of [`Db::apply_sync_ops`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApplyReport {
    /// Ops that changed merge state.
    pub applied: usize,
    /// Ops dominated by already-applied state (idempotent replays included).
    pub stale: usize,
    /// Link rows inserted into `subject_memory_pair_links`.
    pub links_materialized: usize,
    /// Link rows removed from `subject_memory_pair_links`.
    pub links_removed: usize,
    /// Visible links still waiting for an endpoint.
    pub links_pending: usize,
}

/// One `_sync_state` row.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncStateRow {
    pub table_name: String,
    pub row_id: String,
    pub user_id: String,
    pub hlc: Option<String>,
    pub deleted_at_hlc: Option<String>,
    pub schema_ver: i64,
}

struct StoredState {
    hlc: Option<Hlc>,
    deleted_at_hlc: Option<Hlc>,
    value_digest: Option<String>,
}

fn text(s: &str) -> turso::Value {
    turso::Value::Text(s.to_string())
}

fn opt_text(s: &Option<String>) -> turso::Value {
    match s {
        Some(v) => turso::Value::Text(v.clone()),
        None => turso::Value::Null,
    }
}

fn opt_hlc(h: Option<Hlc>) -> turso::Value {
    match h {
        Some(h) => turso::Value::Text(h.encode()),
        None => turso::Value::Null,
    }
}

fn parse_opt_hlc(s: Option<String>) -> Result<Option<Hlc>> {
    s.map(|s| Hlc::decode(&s).map_err(Error::from)).transpose()
}

impl Db {
    /// Applies ops atomically (one transaction) with the CRDT rules above.
    /// Every op is validated before anything is written.
    pub async fn apply_sync_ops(&self, ops: &[SyncOp]) -> Result<ApplyReport> {
        for op in ops {
            op.validate()?;
        }
        let conn = self.connection()?;
        conn.execute("BEGIN", ()).await?;
        match apply_in_tx(&conn, ops).await {
            Ok(report) => {
                conn.execute("COMMIT", ()).await?;
                Ok(report)
            }
            Err(err) => {
                let _ = conn.execute("ROLLBACK", ()).await;
                Err(err)
            }
        }
    }

    /// Lists `_sync_state` rows for a user (debugging and tests).
    pub async fn sync_state_rows(&self, user_id: &str) -> Result<Vec<SyncStateRow>> {
        let conn = self.connection()?;
        let mut rows = conn
            .query(
                "SELECT table_name, row_id, user_id, hlc, deleted_at_hlc, schema_ver
                 FROM _sync_state WHERE user_id = ? ORDER BY table_name, row_id",
                (text(user_id),),
            )
            .await?;
        let mut out = Vec::new();
        while let Some(row) = rows.next().await? {
            out.push(SyncStateRow {
                table_name: get_text(&row, 0)?,
                row_id: get_text(&row, 1)?,
                user_id: get_text(&row, 2)?,
                hlc: get_opt_text(&row, 3)?,
                deleted_at_hlc: get_opt_text(&row, 4)?,
                schema_ver: crate::db::get_i64(&row, 5)?,
            });
        }
        Ok(out)
    }
}

async fn apply_in_tx(conn: &turso::Connection, ops: &[SyncOp]) -> Result<ApplyReport> {
    let mut report = ApplyReport::default();
    let mut users = BTreeSet::new();
    for op in ops {
        let user_id = op.user_id().to_string();
        if users.insert(user_id.clone()) {
            conn.execute(
                "INSERT INTO harness_users (uid) VALUES (?) ON CONFLICT (uid) DO NOTHING",
                (text(&user_id),),
            )
            .await?;
        }
        let table = op.table().as_str();
        let row_id = op.row_id();
        let state = load_state(conn, table, &row_id).await?;
        let hlc = op.hlc();

        if op.is_removal() {
            if state.deleted_at_hlc.is_some_and(|d| hlc <= d) {
                report.stale += 1;
                continue;
            }
            // A remove records the link key only when no state exists yet,
            // so a winning add's key is never overwritten by a remove.
            let first_seen = state.hlc.is_none() && state.deleted_at_hlc.is_none();
            let payload = match op {
                SyncOp::LinkRemove { link, .. } if first_seen => Some(serde_json::to_string(link)?),
                _ => None,
            };
            save_state(
                conn,
                table,
                &row_id,
                &user_id,
                state.hlc,
                Some(hlc),
                &state.value_digest,
                &payload,
            )
            .await?;
            let still_visible = state.hlc.is_some_and(|a| a > hlc);
            if !still_visible {
                remove_base_row(conn, op).await?;
            }
            report.applied += 1;
            continue;
        }

        let digest = match op {
            SyncOp::MemoryPairUpsert { record, .. } => to_hex(&value_digest(record)),
            SyncOp::SubjectUpsert { record, .. } => to_hex(&value_digest(record)),
            SyncOp::LinkAdd { link, .. } => to_hex(&value_digest(link)),
            _ => unreachable!("removals handled above"),
        };
        let wins = match state.hlc {
            None => true,
            Some(cur) if hlc > cur => true,
            Some(cur) if hlc == cur => state
                .value_digest
                .as_deref()
                .is_none_or(|d| digest.as_str() > d),
            Some(_) => false,
        };
        if !wins {
            report.stale += 1;
            continue;
        }
        let payload = match op {
            SyncOp::LinkAdd { link, .. } => Some(serde_json::to_string(link)?),
            _ => None,
        };
        save_state(
            conn,
            table,
            &row_id,
            &user_id,
            Some(hlc),
            state.deleted_at_hlc,
            &Some(digest),
            &payload,
        )
        .await?;
        let visible = state.deleted_at_hlc.is_none_or(|d| hlc > d);
        if visible {
            write_base_row(conn, op).await?;
        } else {
            remove_base_row(conn, op).await?;
        }
        report.applied += 1;
    }
    for user_id in &users {
        reconcile_links(conn, user_id, &mut report).await?;
    }
    Ok(report)
}

async fn load_state(conn: &turso::Connection, table: &str, row_id: &str) -> Result<StoredState> {
    let mut rows = conn
        .query(
            "SELECT hlc, deleted_at_hlc, value_digest FROM _sync_state
             WHERE table_name = ? AND row_id = ?",
            (text(table), text(row_id)),
        )
        .await?;
    match rows.next().await? {
        Some(row) => Ok(StoredState {
            hlc: parse_opt_hlc(get_opt_text(&row, 0)?)?,
            deleted_at_hlc: parse_opt_hlc(get_opt_text(&row, 1)?)?,
            value_digest: get_opt_text(&row, 2)?,
        }),
        None => Ok(StoredState {
            hlc: None,
            deleted_at_hlc: None,
            value_digest: None,
        }),
    }
}

#[allow(clippy::too_many_arguments)]
async fn save_state(
    conn: &turso::Connection,
    table: &str,
    row_id: &str,
    user_id: &str,
    hlc: Option<Hlc>,
    deleted_at_hlc: Option<Hlc>,
    value_digest: &Option<String>,
    payload: &Option<String>,
) -> Result<()> {
    conn.execute(
        "INSERT INTO _sync_state (
            table_name, row_id, user_id, hlc, deleted_at_hlc, value_digest, payload, schema_ver, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (table_name, row_id) DO UPDATE SET
            hlc = excluded.hlc,
            deleted_at_hlc = excluded.deleted_at_hlc,
            value_digest = excluded.value_digest,
            payload = COALESCE(excluded.payload, _sync_state.payload),
            schema_ver = excluded.schema_ver,
            updated_at = excluded.updated_at",
        vec![
            text(table),
            text(row_id),
            text(user_id),
            opt_hlc(hlc),
            opt_hlc(deleted_at_hlc),
            opt_text(value_digest),
            opt_text(payload),
            turso::Value::Integer(SYNC_SCHEMA_VERSION),
            text(&format_timestamp(chrono::Utc::now())),
        ],
    )
    .await?;
    Ok(())
}

async fn local_pair_id(
    conn: &turso::Connection,
    user_id: &str,
    firestore_pair_id: &str,
) -> Result<Option<String>> {
    let mut rows = conn
        .query(
            "SELECT id FROM memory_pairs WHERE user_id = ? AND firestore_pair_id = ?",
            (text(user_id), text(firestore_pair_id)),
        )
        .await?;
    match rows.next().await? {
        Some(row) => Ok(Some(get_text(&row, 0)?)),
        None => Ok(None),
    }
}

async fn local_subject_id(
    conn: &turso::Connection,
    user_id: &str,
    kg_id: &str,
    subject_text: &str,
) -> Result<Option<String>> {
    let det = subject_row_id(user_id, kg_id, subject_text);
    resolve_subject_id(conn, &det, user_id, kg_id, subject_text).await
}

async fn write_base_row(conn: &turso::Connection, op: &SyncOp) -> Result<()> {
    let now = format_timestamp(chrono::Utc::now());
    match op {
        SyncOp::MemoryPairUpsert { record: r, .. } => {
            let ts = crate::db::parse_timestamp(&r.timestamp)?;
            conn.execute(
                "INSERT INTO memory_pairs (
                    id, firestore_pair_id, user_id, kg_id, session_id, title, description,
                    prompt, response, input, output, source, source_context, timestamp,
                    timezone_offset, seed_memories, retrieval_metadata, conversation_embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (user_id, firestore_pair_id) DO UPDATE SET
                    kg_id = excluded.kg_id,
                    session_id = excluded.session_id,
                    title = excluded.title,
                    description = excluded.description,
                    prompt = excluded.prompt,
                    response = excluded.response,
                    input = excluded.input,
                    output = excluded.output,
                    source = excluded.source,
                    source_context = excluded.source_context,
                    timestamp = excluded.timestamp,
                    timezone_offset = excluded.timezone_offset,
                    seed_memories = excluded.seed_memories,
                    retrieval_metadata = excluded.retrieval_metadata,
                    conversation_embedding = excluded.conversation_embedding,
                    updated_at = ?",
                vec![
                    text(&memory_pair_row_id(&r.user_id, &r.firestore_pair_id)),
                    text(&r.firestore_pair_id),
                    text(&r.user_id),
                    text(&r.kg_id),
                    opt_text(&r.session_id),
                    opt_text(&r.title),
                    opt_text(&r.description),
                    opt_text(&r.prompt),
                    opt_text(&r.response),
                    text(&r.input),
                    text(&r.output),
                    opt_text(&r.source),
                    opt_text(&r.source_context),
                    text(&format_timestamp(ts)),
                    turso::Value::Integer(r.timezone_offset as i64),
                    text(&r.seed_memories),
                    text(&r.retrieval_metadata),
                    embedding_or_null(r.conversation_embedding.as_deref())?,
                    text(&now),
                ],
            )
            .await?;
        }
        SyncOp::SubjectUpsert { record: r, .. } => {
            match local_subject_id(conn, &r.user_id, &r.kg_id, &r.subject_text).await? {
                // Existing row keeps its local spelling; identity is canonical.
                Some(id) => {
                    conn.execute(
                        "UPDATE subjects SET description_text = ?, is_key_subject = ?,
                            embedding = ?, updated_at = ? WHERE id = ?",
                        vec![
                            opt_text(&r.description_text),
                            turso::Value::Integer(r.is_key_subject as i64),
                            embedding_or_null(r.embedding.as_deref())?,
                            text(&now),
                            text(&id),
                        ],
                    )
                    .await?;
                }
                None => {
                    conn.execute(
                        "INSERT INTO subjects (
                            id, user_id, kg_id, subject_text, description_text, is_key_subject,
                            embedding, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        vec![
                            text(&subject_row_id(&r.user_id, &r.kg_id, &r.subject_text)),
                            text(&r.user_id),
                            text(&r.kg_id),
                            text(&r.subject_text),
                            opt_text(&r.description_text),
                            turso::Value::Integer(r.is_key_subject as i64),
                            embedding_or_null(r.embedding.as_deref())?,
                            text(&now),
                        ],
                    )
                    .await?;
                }
            }
        }
        // Links materialize in `reconcile_links` once endpoints exist;
        // removals never reach this function.
        _ => {}
    }
    Ok(())
}

async fn remove_base_row(conn: &turso::Connection, op: &SyncOp) -> Result<()> {
    match op {
        SyncOp::MemoryPairUpsert { record: r, .. } => {
            delete_pair(conn, &r.user_id, &r.firestore_pair_id).await?
        }
        SyncOp::MemoryPairDelete {
            user_id,
            firestore_pair_id,
            ..
        } => delete_pair(conn, user_id, firestore_pair_id).await?,
        SyncOp::SubjectUpsert { record: r, .. } => {
            delete_subject(conn, &r.user_id, &r.kg_id, &r.subject_text).await?
        }
        SyncOp::SubjectDelete {
            user_id,
            kg_id,
            subject_text,
            ..
        } => delete_subject(conn, user_id, kg_id, subject_text).await?,
        // Links are removed in `reconcile_links`.
        SyncOp::LinkAdd { .. } | SyncOp::LinkRemove { .. } => {}
    }
    Ok(())
}

async fn delete_pair(
    conn: &turso::Connection,
    user_id: &str,
    firestore_pair_id: &str,
) -> Result<()> {
    if let Some(id) = local_pair_id(conn, user_id, firestore_pair_id).await? {
        conn.execute(
            "DELETE FROM subject_memory_pair_links WHERE pair_id = ?",
            (text(&id),),
        )
        .await?;
        conn.execute("DELETE FROM memory_pairs WHERE id = ?", (text(&id),))
            .await?;
    }
    Ok(())
}

async fn delete_subject(
    conn: &turso::Connection,
    user_id: &str,
    kg_id: &str,
    subject_text: &str,
) -> Result<()> {
    if let Some(id) = local_subject_id(conn, user_id, kg_id, subject_text).await? {
        conn.execute(
            "DELETE FROM subject_memory_pair_links WHERE subject_id = ?",
            (text(&id),),
        )
        .await?;
        conn.execute("DELETE FROM subjects WHERE id = ?", (text(&id),))
            .await?;
    }
    Ok(())
}

/// Brings `subject_memory_pair_links` in line with the link states of one
/// user. A per-user scan, like the harness's other local brute-force paths.
async fn reconcile_links(
    conn: &turso::Connection,
    user_id: &str,
    report: &mut ApplyReport,
) -> Result<()> {
    let mut states = Vec::new();
    {
        let mut rows = conn
            .query(
                "SELECT hlc, deleted_at_hlc, payload FROM _sync_state
                 WHERE user_id = ? AND table_name = ?",
                (
                    text(user_id),
                    text(SyncTable::SubjectMemoryPairLinks.as_str()),
                ),
            )
            .await?;
        while let Some(row) = rows.next().await? {
            let add = parse_opt_hlc(get_opt_text(&row, 0)?)?;
            let del = parse_opt_hlc(get_opt_text(&row, 1)?)?;
            let Some(payload) = get_opt_text(&row, 2)? else {
                continue;
            };
            let key: LinkKey = serde_json::from_str(&payload)?;
            let visible = match (add, del) {
                (Some(_), None) => true,
                (Some(a), Some(d)) => a > d,
                (None, _) => false,
            };
            states.push((key, visible));
        }
    }
    for (key, visible) in states {
        let pair = local_pair_id(conn, &key.user_id, &key.firestore_pair_id).await?;
        let subject = local_subject_id(conn, &key.user_id, &key.kg_id, &key.subject_text).await?;
        match (pair, subject) {
            (Some(pair_id), Some(subject_id)) if visible => {
                let n = conn
                    .execute(
                        "INSERT INTO subject_memory_pair_links (subject_id, pair_id, user_id, kg_id)
                         VALUES (?, ?, ?, ?)
                         ON CONFLICT (subject_id, pair_id) DO NOTHING",
                        (
                            text(&subject_id),
                            text(&pair_id),
                            text(&key.user_id),
                            text(&key.kg_id),
                        ),
                    )
                    .await?;
                report.links_materialized += n as usize;
            }
            (Some(pair_id), Some(subject_id)) => {
                let n = conn
                    .execute(
                        "DELETE FROM subject_memory_pair_links WHERE subject_id = ? AND pair_id = ?",
                        (text(&subject_id), text(&pair_id)),
                    )
                    .await?;
                report.links_removed += n as usize;
            }
            _ if visible => report.links_pending += 1,
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::crdt::tests::{link, offline_scenario, pair, subject};
    use crate::sync::crdt::{merge_sync_ops, MergedView};
    use crate::sync::hlc::{DeviceId, HybridClock};

    /// (pairs by firestore id + title, subjects by canonical text + description,
    /// links by canonical subject + firestore pair id).
    type SyncView = (
        Vec<(String, Option<String>)>,
        Vec<(String, Option<String>)>,
        Vec<(String, String)>,
    );

    /// Reads the visible synced rows back out of a Db, normalized like
    /// [`MergedView`] (subjects compared by canonical text).
    async fn db_view(db: &Db, user: &str) -> SyncView {
        let conn = db.connection().unwrap();
        let mut pairs = Vec::new();
        let mut rows = conn
            .query(
                "SELECT firestore_pair_id, title FROM memory_pairs WHERE user_id = ? ORDER BY firestore_pair_id",
                (text(user),),
            )
            .await
            .unwrap();
        while let Some(row) = rows.next().await.unwrap() {
            pairs.push((get_text(&row, 0).unwrap(), get_opt_text(&row, 1).unwrap()));
        }
        drop(rows);
        let mut subjects = Vec::new();
        let mut rows = conn
            .query(
                "SELECT subject_text, description_text FROM subjects WHERE user_id = ?",
                (text(user),),
            )
            .await
            .unwrap();
        while let Some(row) = rows.next().await.unwrap() {
            subjects.push((
                crate::sync::ids::canonical_subject_text(&get_text(&row, 0).unwrap()),
                get_opt_text(&row, 1).unwrap(),
            ));
        }
        subjects.sort();
        drop(rows);
        let mut links = Vec::new();
        let mut rows = conn
            .query(
                "SELECT s.subject_text, p.firestore_pair_id FROM subject_memory_pair_links l
                 JOIN subjects s ON s.id = l.subject_id
                 JOIN memory_pairs p ON p.id = l.pair_id
                 WHERE l.user_id = ?",
                (text(user),),
            )
            .await
            .unwrap();
        while let Some(row) = rows.next().await.unwrap() {
            links.push((
                crate::sync::ids::canonical_subject_text(&get_text(&row, 0).unwrap()),
                get_text(&row, 1).unwrap(),
            ));
        }
        links.sort();
        (pairs, subjects, links)
    }

    fn view_tuples(v: &MergedView) -> SyncView {
        let mut pairs: Vec<_> = v
            .memory_pairs
            .iter()
            .map(|p| (p.firestore_pair_id.clone(), p.title.clone()))
            .collect();
        pairs.sort();
        let mut subjects: Vec<_> = v
            .subjects
            .iter()
            .map(|s| {
                (
                    crate::sync::ids::canonical_subject_text(&s.subject_text),
                    s.description_text.clone(),
                )
            })
            .collect();
        subjects.sort();
        let mut links: Vec<_> = v
            .links
            .iter()
            .map(|l| {
                (
                    crate::sync::ids::canonical_subject_text(&l.subject_text),
                    l.firestore_pair_id.clone(),
                )
            })
            .collect();
        links.sort();
        (pairs, subjects, links)
    }

    #[tokio::test]
    async fn offline_devices_converge_in_turso() {
        let (a, b) = offline_scenario();
        // Device A: own ops, then B's (one batch each). Device B: reverse,
        // op by op, with every op replayed twice.
        let db_a = Db::open_memory().await.unwrap();
        db_a.apply_sync_ops(&a).await.unwrap();
        db_a.apply_sync_ops(&b).await.unwrap();
        let db_b = Db::open_memory().await.unwrap();
        for op in b.iter().chain(a.iter()).rev() {
            db_b.apply_sync_ops(std::slice::from_ref(op)).await.unwrap();
            let replay = db_b.apply_sync_ops(std::slice::from_ref(op)).await.unwrap();
            assert_eq!(replay.applied, 0, "replay is idempotent");
        }
        let va = db_view(&db_a, "user-1").await;
        let vb = db_view(&db_b, "user-1").await;
        assert_eq!(va, vb);

        let all: Vec<SyncOp> = a.iter().chain(b.iter()).cloned().collect();
        let pure = merge_sync_ops(None, &all).unwrap().view();
        assert_eq!(
            va,
            view_tuples(&pure),
            "Turso replica matches the pure CRDT"
        );
        assert_eq!(va.2, vec![("turso".to_string(), "p3".to_string())]);

        // retrieval_events never acquires sync state.
        let state = db_a.sync_state_rows("user-1").await.unwrap();
        assert!(!state.is_empty());
        assert!(state.iter().all(|r| r.table_name != "retrieval_events"));
        assert!(state.iter().all(|r| r.schema_ver == SYNC_SCHEMA_VERSION));
    }

    #[tokio::test]
    async fn links_wait_for_endpoints_and_deterministic_ids_join() {
        let db = Db::open_memory().await.unwrap();
        let mut c = HybridClock::new(DeviceId([7; 16]));
        let r = db
            .apply_sync_ops(&[SyncOp::LinkAdd {
                hlc: c.tick(1),
                link: link("u", "Rust", "p1"),
            }])
            .await
            .unwrap();
        assert_eq!(r.links_pending, 1);
        let r = db
            .apply_sync_ops(&[
                SyncOp::MemoryPairUpsert {
                    hlc: c.tick(2),
                    record: pair("u", "p1", "t"),
                },
                SyncOp::SubjectUpsert {
                    hlc: c.tick(3),
                    record: subject("u", "rust ", "d"),
                },
            ])
            .await
            .unwrap();
        assert_eq!(r.links_materialized, 1);
        let conn = db.connection().unwrap();
        let mut rows = conn
            .query(
                "SELECT subject_id, pair_id FROM subject_memory_pair_links",
                (),
            )
            .await
            .unwrap();
        let row = rows.next().await.unwrap().unwrap();
        assert_eq!(
            get_text(&row, 0).unwrap(),
            subject_row_id("u", "user_memories_u", "Rust")
        );
        assert_eq!(get_text(&row, 1).unwrap(), memory_pair_row_id("u", "p1"));
        drop(rows);

        // Tombstoning the pair removes its link rows too.
        db.apply_sync_ops(&[SyncOp::MemoryPairDelete {
            hlc: c.tick(4),
            user_id: "u".into(),
            firestore_pair_id: "p1".into(),
        }])
        .await
        .unwrap();
        let mut rows = conn
            .query("SELECT COUNT(*) FROM subject_memory_pair_links", ())
            .await
            .unwrap();
        let n = crate::db::get_i64(&rows.next().await.unwrap().unwrap(), 0).unwrap();
        assert_eq!(n, 0);
    }

    #[tokio::test]
    async fn invalid_batch_writes_nothing() {
        let db = Db::open_memory().await.unwrap();
        let mut c = HybridClock::new(DeviceId([7; 16]));
        let mut bad = pair("u", "p2", "t");
        bad.timestamp = "not a time".into();
        let err = db
            .apply_sync_ops(&[
                SyncOp::MemoryPairUpsert {
                    hlc: c.tick(1),
                    record: pair("u", "p1", "t"),
                },
                SyncOp::MemoryPairUpsert {
                    hlc: c.tick(2),
                    record: bad,
                },
            ])
            .await;
        assert!(err.is_err());
        assert!(db.sync_state_rows("u").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn legacy_v4_rows_are_resolved_by_natural_key() {
        let db = Db::open_memory().await.unwrap();
        db.upsert_user("u").await.unwrap();
        let conn = db.connection().unwrap();
        conn.execute(
            "INSERT INTO subjects (id, user_id, kg_id, subject_text) VALUES ('legacy-v4', 'u', 'user_memories_u', 'Rust')",
            (),
        )
        .await
        .unwrap();
        let mut c = HybridClock::new(DeviceId([7; 16]));
        db.apply_sync_ops(&[SyncOp::SubjectUpsert {
            hlc: c.tick(1),
            record: subject("u", "Rust", "synced"),
        }])
        .await
        .unwrap();
        let mut rows = conn
            .query("SELECT id, description_text FROM subjects", ())
            .await
            .unwrap();
        let row = rows.next().await.unwrap().unwrap();
        assert_eq!(get_text(&row, 0).unwrap(), "legacy-v4");
        assert_eq!(get_opt_text(&row, 1).unwrap().as_deref(), Some("synced"));
        assert!(rows.next().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn legacy_v4_rows_are_resolved_by_canonical_spelling() {
        let db = Db::open_memory().await.unwrap();
        db.upsert_user("u").await.unwrap();
        let conn = db.connection().unwrap();
        conn.execute(
            "INSERT INTO subjects (id, user_id, kg_id, subject_text) VALUES ('legacy-v4', 'u', 'user_memories_u', 'Rust Lang')",
            (),
        )
        .await
        .unwrap();
        // Same canonical subject in another knowledge graph is not a match.
        conn.execute(
            "INSERT INTO subjects (id, user_id, kg_id, subject_text) VALUES ('other-kg', 'u', 'other_kg', 'rust lang')",
            (),
        )
        .await
        .unwrap();

        // Sync apply with a different case/whitespace spelling reuses the row.
        let mut c = HybridClock::new(DeviceId([7; 16]));
        db.apply_sync_ops(&[SyncOp::SubjectUpsert {
            hlc: c.tick(1),
            record: subject("u", "rust  lang", "synced"),
        }])
        .await
        .unwrap();

        // So does a local upsert.
        let local = db
            .upsert_subject(crate::db::UpsertSubjectParams {
                user_id: "u".to_string(),
                kg_id: "user_memories_u".to_string(),
                subject_text: " RUST lang ".to_string(),
                description_text: String::new(),
                is_key_subject: true,
                embedding: None,
            })
            .await
            .unwrap();
        assert_eq!(local.id, "legacy-v4");
        assert_eq!(local.subject_text, "Rust Lang", "stored spelling kept");

        let mut rows = conn
            .query(
                "SELECT id, description_text FROM subjects WHERE kg_id = 'user_memories_u'",
                (),
            )
            .await
            .unwrap();
        let row = rows.next().await.unwrap().unwrap();
        assert_eq!(get_text(&row, 0).unwrap(), "legacy-v4");
        assert_eq!(get_opt_text(&row, 1).unwrap().as_deref(), Some("synced"));
        assert!(rows.next().await.unwrap().is_none(), "no duplicate row");
    }
}
