//! In-memory session log buffer (epic 3447 / sc-3451, sc-3453).
//!
//! A bounded ring buffer of captured output lines that the app can read back to
//! show "what happened this session" — most importantly the GPU routing
//! decisions (`gpu_route_decision`), claim contention (`claim_lock_contention`)
//! and the worker generation phases — without log-archaeology across the three
//! append-only files in `~/Library/Logs/SceneWorks/`.
//!
//! Two consumers share this type so the entry shape is identical on both surfaces:
//! - the **desktop** holds one process-global buffer, fed by the sidecar stdout
//!   capture in `apps/desktop/src/setup.rs` (api + worker + mlx-worker), read by
//!   the `get_session_logs` Tauri command;
//! - the **API** holds its own buffer of the structured events it emits, served by
//!   `GET /api/v1/logs` for headless/web/Docker runtimes that have no desktop wrapper.

use std::collections::VecDeque;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::time::utc_now;

/// One captured log line, tagged with its origin and severity (the **declared**
/// `level` from the tracing backbone when present, else inferred), plus the parsed
/// structured event when the line was a JSON object (the worker's `emit_worker_event`
/// output or the API's `gpu_route_decision`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogEntry {
    /// Monotonic per-buffer sequence number. Clients pass the highest seq they've
    /// seen back as `afterSeq` to tail only new lines.
    pub seq: u64,
    /// Origin stream: `api` | `worker` | `mlx-worker` (desktop), or `api` (API buffer).
    pub source: String,
    /// Severity: the declared `level` carried by the tracing envelope
    /// (`error`/`warn`/`info`/`debug`), or — for legacy/plain lines — inferred.
    pub level: String,
    /// Best-effort timestamp: the event's `reportedAt` when present, else capture time.
    pub timestamp: String,
    /// Human-facing one-liner: a compact event summary, or the raw line.
    pub message: String,
    /// The parsed structured event, when the line was a JSON object.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub event: Option<Value>,
    /// The original captured line, verbatim.
    pub raw: String,
}

/// Filter/window for [`SessionLog::query`].
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LogQuery {
    /// Only return entries with `seq` strictly greater than this (incremental tail).
    pub after_seq: Option<u64>,
    /// Cap on returned entries (newest-N after filtering). Defaults to 500, max 5000.
    pub limit: Option<usize>,
    /// Restrict to a single source.
    pub source: Option<String>,
    /// Restrict to a single level.
    pub level: Option<String>,
    /// Case-insensitive substring match against the raw line.
    pub search: Option<String>,
}

const DEFAULT_CAPACITY: usize = 5000;
/// Retain at most 512 additional search bytes per entry (about 7.4 MiB across the default three
/// lanes). Very large attacker-controlled log lines are searched without a retained duplicate.
const MAX_CACHED_SEARCH_BYTES: usize = 512;

/// Retention lanes, each its own `capacity`-bounded ring. A single shared ring let
/// routine traffic (request timings, job polls) evict every warning and error within
/// a couple of hours, so the Logs screen's Error filter found nothing even though it
/// re-queried the whole buffer. `error` and `warn` keep their own history; every other
/// level (`info`, `debug`, anything undeclared) shares the routine lane.
const LANE_ERROR: usize = 0;
const LANE_WARN: usize = 1;
const LANE_ROUTINE: usize = 2;
const LANE_COUNT: usize = 3;

fn lane_for_level(level: &str) -> usize {
    match level {
        "error" => LANE_ERROR,
        "warn" => LANE_WARN,
        _ => LANE_ROUTINE,
    }
}

/// A thread-safe set of bounded ring buffers of [`LogEntry`], partitioned by
/// severity (see [`LANE_COUNT`]) and sharing one monotonic seq.
pub struct SessionLog {
    inner: Mutex<Inner>,
}

struct BufferedLogEntry {
    entry: LogEntry,
    // Only duplicate short redacted text if the ASCII case fold changes it.
    search_text: Option<Box<str>>,
}

/// Fold the query once and build its longest-prefix table for allocation-free searches of
/// long entries. ASCII folding preserves UTF-8 bytes outside ASCII, exactly like the old
/// `to_ascii_lowercase().contains(...)` search. Prefix matching also bounds repetitive inputs
/// to linear time without retaining another copy of the log line.
struct LogSearch {
    folded: String,
    prefix: Vec<usize>,
}

impl LogSearch {
    fn new(query: &str) -> Self {
        let folded = query.to_ascii_lowercase();
        let bytes = folded.as_bytes();
        let mut prefix = vec![0; bytes.len()];
        let mut matched = 0;
        for i in 1..bytes.len() {
            while matched > 0 && bytes[i] != bytes[matched] {
                matched = prefix[matched - 1];
            }
            if bytes[i] == bytes[matched] {
                matched += 1;
            }
            prefix[i] = matched;
        }
        Self { folded, prefix }
    }

    fn matches_uncached(&self, text: &str) -> bool {
        let needle = self.folded.as_bytes();
        if needle.is_empty() {
            return true;
        }
        let mut matched = 0;
        for byte in text.bytes().map(|byte| byte.to_ascii_lowercase()) {
            while matched > 0 && byte != needle[matched] {
                matched = self.prefix[matched - 1];
            }
            if byte == needle[matched] {
                matched += 1;
                if matched == needle.len() {
                    return true;
                }
            }
        }
        false
    }
}

impl BufferedLogEntry {
    fn new(entry: LogEntry) -> Self {
        let search_text = (entry.raw.len() <= MAX_CACHED_SEARCH_BYTES
            && entry.raw.bytes().any(|byte| byte.is_ascii_uppercase()))
        .then(|| entry.raw.to_ascii_lowercase().into_boxed_str());
        Self { entry, search_text }
    }

    fn matches_search(&self, search: &LogSearch) -> bool {
        if let Some(folded) = &self.search_text {
            return folded.contains(search.folded.as_str());
        }
        if self.entry.raw.len() <= MAX_CACHED_SEARCH_BYTES {
            return self.entry.raw.contains(search.folded.as_str());
        }
        search.matches_uncached(&self.entry.raw)
    }
}

struct Inner {
    lanes: [VecDeque<BufferedLogEntry>; LANE_COUNT],
    next_seq: u64,
    capacity: usize,
}

impl Default for SessionLog {
    fn default() -> Self {
        Self::with_capacity(DEFAULT_CAPACITY)
    }
}

impl SessionLog {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(Inner {
                lanes: Default::default(),
                next_seq: 0,
                capacity: capacity.max(1),
            }),
        }
    }

    /// Ingest a captured chunk from `source`. The chunk may contain multiple lines
    /// (or a partial line with a trailing newline); each non-blank line becomes one
    /// entry with a parsed event, inferred level, and monotonic seq.
    pub fn push_line(&self, source: &str, chunk: &str) {
        let mut guard = self.inner.lock().expect("session log lock");
        for line in chunk.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            if line.trim().is_empty() {
                continue;
            }
            let seq = guard.next_seq;
            guard.next_seq = guard.next_seq.saturating_add(1);
            let line = redact_secrets(line);
            let entry = classify(source, &line, seq);
            let capacity = guard.capacity;
            let lane = &mut guard.lanes[lane_for_level(&entry.level)];
            lane.push_back(BufferedLogEntry::new(entry));
            while lane.len() > capacity {
                lane.pop_front();
            }
        }
    }

    /// Return the matching entries, oldest→newest, capped to the newest `limit`.
    /// A `level` filter reads only that level's lane, so it sees that lane's full
    /// retained history rather than whatever survived in a shared ring.
    pub fn query(&self, query: &LogQuery) -> Vec<LogEntry> {
        let guard = self.inner.lock().expect("session log lock");
        let limit = query.limit.unwrap_or(500).clamp(1, 5000);
        let search = query.search.as_deref().map(LogSearch::new);
        let matches = |buffered: &BufferedLogEntry| {
            let entry = &buffered.entry;
            query.after_seq.is_none_or(|seq| entry.seq > seq)
                && query
                    .source
                    .as_deref()
                    .is_none_or(|source| entry.source == source)
                && query
                    .level
                    .as_deref()
                    .is_none_or(|level| entry.level == level)
                && search
                    .as_ref()
                    .is_none_or(|search| buffered.matches_search(search))
        };
        let lanes: Vec<&VecDeque<BufferedLogEntry>> = match query.level.as_deref() {
            Some(level) => vec![&guard.lanes[lane_for_level(level)]],
            None => guard.lanes.iter().collect(),
        };
        // F-093: walk each lane newest→oldest and stop after `limit` matches, instead
        // of cloning every matching entry (up to the full 5000-deep buffer) and then
        // `split_off`ing down to `limit`. Candidates are gathered by reference and only
        // the returned `limit` are cloned, so the buffer mutex — contended with
        // `push_line` on the stdout capture threads — drops far sooner on the hot
        // polling path.
        let mut candidates: Vec<&LogEntry> = lanes
            .into_iter()
            .flat_map(|lane| {
                lane.iter()
                    .rev()
                    .filter(|entry| matches(entry))
                    .take(limit)
                    .map(|buffered| &buffered.entry)
            })
            .collect();
        // Lanes interleave in time; seq is the shared global order.
        candidates.sort_unstable_by_key(|entry| entry.seq);
        let skip = candidates.len().saturating_sub(limit);
        candidates.into_iter().skip(skip).cloned().collect()
    }

    /// The next seq that would be assigned — i.e. one past the newest entry.
    pub fn next_seq(&self) -> u64 {
        self.inner.lock().expect("session log lock").next_seq
    }
}

// The `"` and `\'` terminators cover the JSON string shape (`"token":"abc"`,
// after the value-opening quote is skipped by `redact_marker_value`); `&` and
// whitespace cover URL query / header / flag shapes.
const VALUE_TERMINATORS: &[char] = &['&', '"', '\'', ' ', '\t', '<', '>', ',', '}'];

fn redact_secrets(line: &str) -> String {
    // Cover query, CLI, JSON and YAML-style key/value shapes, including whitespace
    // around the delimiter. Secret-bearing callers are inconsistent about whether
    // they spell API key with an underscore, so both common forms are included.
    let mut line = line.to_owned();
    for key in [
        "token",
        "access_token",
        "api_key",
        "apikey",
        "secret",
        "password",
    ] {
        line = redact_key_value(line, key);
    }
    // Bearer credential, in both `Bearer abc` and `"Bearer abc"` forms.
    let line = redact_marker_value(line, "bearer ", VALUE_TERMINATORS);
    redact_authorization_header(line)
}

fn redact_key_value(mut output: String, key: &str) -> String {
    let mut lowered = output.to_ascii_lowercase();
    let mut search_from = 0;
    while let Some(relative_start) = lowered[search_from..].find(key) {
        let start = search_from + relative_start;
        let end = start + key.len();
        let boundary_before = start == 0
            || !lowered.as_bytes()[start - 1].is_ascii_alphanumeric()
                && lowered.as_bytes()[start - 1] != b'_';
        let mut cursor = end;
        if cursor < output.len() && output.as_bytes()[cursor] == b'"' {
            cursor += 1;
        }
        while cursor < output.len() && matches!(output.as_bytes()[cursor], b' ' | b'\t') {
            cursor += 1;
        }
        let delimiter = output.as_bytes().get(cursor).copied();
        if !boundary_before || !matches!(delimiter, Some(b'=') | Some(b':')) {
            search_from = end;
            continue;
        }
        cursor += 1;
        while cursor < output.len() && matches!(output.as_bytes()[cursor], b' ' | b'\t') {
            cursor += 1;
        }
        let quote = output
            .as_bytes()
            .get(cursor)
            .copied()
            .filter(|value| matches!(value, b'"' | b'\''));
        if quote.is_some() {
            cursor += 1;
        }
        let value_start = cursor;
        let value_end = if let Some(quote) = quote {
            output[value_start..]
                .bytes()
                .position(|value| value == quote)
                .map(|offset| value_start + offset)
                .unwrap_or(output.len())
        } else {
            output[value_start..]
                .char_indices()
                .find_map(|(index, character)| {
                    VALUE_TERMINATORS
                        .contains(&character)
                        .then_some(value_start + index)
                })
                .unwrap_or(output.len())
        };
        if value_end == value_start {
            search_from = value_start;
            continue;
        }
        output.replace_range(value_start..value_end, "[REDACTED]");
        lowered.replace_range(value_start..value_end, "[redacted]");
        search_from = value_start + "[REDACTED]".len();
    }
    output
}

fn redact_marker_value(mut output: String, marker: &str, terminators: &[char]) -> String {
    // ASCII case folding preserves UTF-8 byte offsets. Keep one parallel search buffer and update
    // only each replacement span instead of allocating/lowercasing the full line per occurrence.
    let mut lowered = output.to_ascii_lowercase();
    let mut search_from = 0;
    loop {
        let Some(relative_start) = lowered[search_from..].find(marker) else {
            return output;
        };
        let start = search_from + relative_start;
        let value_start = start + marker.len();
        let value_end = output[value_start..]
            .char_indices()
            .find_map(|(index, character)| {
                terminators
                    .contains(&character)
                    .then_some(value_start + index)
            })
            .unwrap_or(output.len());
        // An immediately-terminated marker (e.g. `token=&…`) has no value here.
        // Previously this returned the whole line, so any *later* real occurrence
        // stayed unredacted (F-072). Advance past this marker and keep scanning.
        if value_end == value_start {
            search_from = value_start;
            continue;
        }
        output.replace_range(value_start..value_end, "[REDACTED]");
        lowered.replace_range(value_start..value_end, "[redacted]");
        search_from = value_start + "[REDACTED]".len();
    }
}

fn redact_authorization_header(mut output: String) -> String {
    let mut lowered = output.to_ascii_lowercase();
    let mut search_from = 0;
    loop {
        let Some(relative_start) = lowered[search_from..].find("authorization:") else {
            return output;
        };
        let start = search_from + relative_start;
        let after_colon = start + "authorization:".len();
        // Skip optional whitespace, then an optional value-opening quote (the JSON
        // `"authorization":"Bearer …"` shape). Redact from there.
        let mut value_start = after_colon;
        let bytes = output.as_bytes();
        while value_start < output.len() && matches!(bytes[value_start], b' ' | b'\t') {
            value_start += 1;
        }
        // A quoted value (JSON) terminates at its closing quote; a bare header
        // value (`Authorization: Bearer abc123`) has no quote and runs to
        // end-of-line. Previously this always replaced to end-of-line, clobbering
        // any trailing JSON fields on the same line (F-072).
        let quoted = value_start < output.len() && bytes[value_start] == b'"';
        if quoted {
            value_start += 1; // step over the opening quote
        }
        let value_end = if quoted {
            output[value_start..]
                .find('"')
                .map(|offset| value_start + offset)
                .unwrap_or(output.len())
        } else {
            // Bare header form: redact the whole credential to end-of-line, but
            // stop at a structural JSON delimiter if one follows on the line.
            output[value_start..]
                .find(['"', ',', '}'])
                .map(|offset| value_start + offset)
                .unwrap_or(output.len())
        };
        if value_end == value_start {
            search_from = after_colon;
            continue;
        }
        output.replace_range(value_start..value_end, "[REDACTED]");
        lowered.replace_range(value_start..value_end, "[redacted]");
        search_from = value_start + "[REDACTED]".len();
    }
}

fn classify(source: &str, line: &str, seq: u64) -> LogEntry {
    let event = serde_json::from_str::<Value>(line)
        .ok()
        .filter(Value::is_object);
    let level = infer_level(source, line, event.as_ref());
    let timestamp = event
        .as_ref()
        .and_then(|value| value.get("reportedAt"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(utc_now);
    let message = event
        .as_ref()
        .and_then(summarize_event)
        .unwrap_or_else(|| line.to_owned());
    LogEntry {
        seq,
        source: source.to_owned(),
        level,
        timestamp,
        message,
        event,
        raw: line.to_owned(),
    }
}

/// Severity for a captured line. A **declared** `level` field (emitted by the
/// `tracing` backbone, [`crate::observability`]) is authoritative and used verbatim
/// — this is what makes the Logs-screen `level` filter trustworthy. Only legacy /
/// plain lines that lack a declared level fall back to the heuristic: a structured
/// `event` name ending in `_failed`/`_error`, or an `error`/`errorType` field, is an
/// error; `claim_lock_contention` is a warn; otherwise sniff the raw text.
fn infer_level(_source: &str, line: &str, event: Option<&Value>) -> String {
    if let Some(event) = event {
        // Declared level wins, verbatim (the sceneworks tracing envelope always
        // carries one). This is what makes the filter trustworthy — e.g. a 4xx
        // `api_error` is emitted at `debug` and must STAY debug, not get re-promoted
        // to error by the `_error`-suffix heuristic below. Only legacy / plain lines
        // with no declared level fall through to the heuristic.
        if let Some(declared) = event.get("level").and_then(Value::as_str) {
            let declared = declared.trim().to_ascii_lowercase();
            if !declared.is_empty() {
                return declared;
            }
        }
        let name = event.get("event").and_then(Value::as_str).unwrap_or("");
        if name.ends_with("_failed")
            || name.ends_with("_error")
            || event.get("error").is_some_and(|v| !v.is_null())
            || event.get("errorType").is_some_and(|v| !v.is_null())
        {
            return "error".to_owned();
        }
        if name == "claim_lock_contention" || name.contains("warn") {
            return "warn".to_owned();
        }
        return "info".to_owned();
    }
    let lowered = line.to_ascii_lowercase();
    if lowered.contains("panic")
        || lowered.contains("traceback")
        || lowered.contains("error")
        || lowered.contains("_failed")
        || lowered.contains("failed:")
    {
        "error".to_owned()
    } else if lowered.contains("warn") {
        "warn".to_owned()
    } else {
        "info".to_owned()
    }
}

/// Compact one-liner for a structured event: the event name plus a curated set of
/// high-signal fields when present, so the routing/claim story reads at a glance.
fn summarize_event(event: &Value) -> Option<String> {
    // A structured event without an `event` name (e.g. a plain `tracing` message
    // routed through the backbone) summarizes to its `message` field, so the Logs
    // screen shows readable text rather than the raw JSON line.
    let Some(name) = event.get("event").and_then(Value::as_str) else {
        return event
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_owned);
    };
    let mut summary = name.to_owned();
    const FIELDS: &[&str] = &[
        "decision",
        "reason",
        "model",
        "jobId",
        "gpuId",
        "adapter",
        "imageIndex",
        "imageCount",
        "consecutiveFailures",
        "status",
        "path",
        "detail",
        "error",
    ];
    for field in FIELDS {
        if let Some(value) = event.get(*field) {
            if value.is_null() {
                continue;
            }
            let rendered = match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            summary.push_str(&format!(" {field}={rendered}"));
        }
    }
    Some(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_structured_event_with_summary_and_level() {
        let log = SessionLog::with_capacity(16);
        log.push_line(
            "api",
            &json!({
                "event": "gpu_route_decision",
                "decision": "claimed_by_candle",
                "reason": "candle_worker",
                "model": "qwen_image_edit_2511_lightning",
                "jobId": "job_1",
                "reportedAt": "2026-06-07T00:00:00Z"
            })
            .to_string(),
        );
        let entries = log.query(&LogQuery::default());
        assert_eq!(entries.len(), 1);
        let entry = &entries[0];
        assert_eq!(entry.source, "api");
        assert_eq!(entry.level, "info");
        assert_eq!(entry.timestamp, "2026-06-07T00:00:00Z");
        assert!(entry.message.contains("gpu_route_decision"));
        assert!(entry.message.contains("decision=claimed_by_candle"));
        assert!(entry.message.contains("reason=candle_worker"));
        assert!(entry.event.is_some());
    }

    #[test]
    fn declared_level_overrides_heuristic() {
        let log = SessionLog::with_capacity(16);
        // A 4xx `api_error` is declared at debug — the name ends in `_error`, which
        // the heuristic would promote to error, but the declared level must win so the
        // error filter stays trustworthy.
        log.push_line(
            "api",
            &json!({ "event": "api_error", "level": "debug", "status": 404 }).to_string(),
        );
        // A declared error level is honored even when the text has no error markers.
        log.push_line(
            "api",
            &json!({ "event": "gpu_route_decision", "level": "error" }).to_string(),
        );
        // No declared level -> fall back to the heuristic (legacy / Python worker line).
        log.push_line(
            "worker",
            &json!({ "event": "image_inference_failed", "error": "boom" }).to_string(),
        );
        let entries = log.query(&LogQuery::default());
        assert_eq!(
            entries[0].level, "debug",
            "declared debug wins over _error suffix"
        );
        assert_eq!(entries[1].level, "error", "declared error honored verbatim");
        assert_eq!(
            entries[2].level, "error",
            "heuristic still applies with no level"
        );
    }

    #[test]
    fn failed_event_and_contention_levels() {
        let log = SessionLog::with_capacity(16);
        log.push_line(
            "mlx-worker",
            &json!({ "event": "image_inference_failed", "jobId": "j", "error": "boom" })
                .to_string(),
        );
        log.push_line(
            "worker",
            &json!({ "event": "claim_lock_contention", "consecutiveFailures": 3 }).to_string(),
        );
        log.push_line("worker", "plain info line");
        log.push_line("worker", "Traceback (most recent call last):");
        let entries = log.query(&LogQuery::default());
        assert_eq!(entries[0].level, "error");
        assert_eq!(entries[1].level, "warn");
        assert_eq!(entries[2].level, "info");
        assert_eq!(entries[3].level, "error");
    }

    #[test]
    fn splits_multiline_chunks_and_drops_blank_lines() {
        let log = SessionLog::with_capacity(16);
        log.push_line("worker", "first\n\nsecond\r\n");
        let entries = log.query(&LogQuery::default());
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].raw, "first");
        assert_eq!(entries[1].raw, "second");
        assert_eq!(entries[0].seq, 0);
        assert_eq!(entries[1].seq, 1);
    }

    #[test]
    fn redacts_secret_shapes_on_ingest() {
        let log = SessionLog::with_capacity(16);
        log.push_line(
            "worker",
            "fetch https://example.test/model?token=secret-value&x=1 Authorization: Bearer abc123",
        );
        log.push_line(
            "api",
            &json!({
                "event": "download_started",
                "url": "https://example.test/file?access_token=hidden",
                "authorization": "Bearer nested-secret"
            })
            .to_string(),
        );

        let entries = log.query(&LogQuery::default());
        assert!(entries[0].raw.contains("token=[REDACTED]&x=1"));
        assert!(entries[0].raw.contains("Authorization: [REDACTED]"));
        assert!(!entries[0].raw.contains("secret-value"));
        assert!(entries[1].raw.contains("access_token=[REDACTED]"));
        assert!(!entries[1].raw.contains("nested-secret"));
        assert_eq!(
            entries[1]
                .event
                .as_ref()
                .and_then(|event| event.get("url"))
                .and_then(Value::as_str),
            Some("https://example.test/file?access_token=[REDACTED]")
        );
    }

    #[test]
    fn empty_marker_value_does_not_abandon_later_occurrence() {
        // F-072: a first `token=` with no value (immediately terminated) must not
        // short-circuit redaction — a later real `token=` on the same line has to
        // still be redacted.
        let log = SessionLog::with_capacity(4);
        log.push_line("worker", "token=&next token=real-secret&x=1");
        let entry = &log.query(&LogQuery::default())[0];
        assert!(
            !entry.raw.contains("real-secret"),
            "later token= must still be redacted: {}",
            entry.raw
        );
        assert!(entry.raw.contains("token=[REDACTED]&x=1"));
    }

    #[test]
    fn redacts_json_shaped_secret_values() {
        // F-072: JSON `"token":"abc"` shapes match no `key=value` marker, so they
        // previously survived. The dedicated JSON pass must redact them (both the
        // no-space and spaced serializations), leaving surrounding fields intact.
        let log = SessionLog::with_capacity(4);
        log.push_line(
            "api",
            r#"{"token":"jwt-secret","api_key": "sk-abc","keep":"value"}"#,
        );
        let entry = &log.query(&LogQuery::default())[0];
        assert!(!entry.raw.contains("jwt-secret"), "raw: {}", entry.raw);
        assert!(!entry.raw.contains("sk-abc"), "raw: {}", entry.raw);
        assert!(
            entry.raw.contains("\"keep\":\"value\""),
            "non-secret field preserved: {}",
            entry.raw
        );
        // Still valid JSON after redaction.
        let event = entry.event.as_ref().expect("event parses");
        assert_eq!(event.get("keep").and_then(Value::as_str), Some("value"));
        assert_eq!(
            event.get("token").and_then(Value::as_str),
            Some("[REDACTED]")
        );
    }

    #[test]
    fn redacts_whitespace_tolerant_yaml_and_secret_key_variants() {
        let log = SessionLog::with_capacity(8);
        log.push_line("worker", "token : yaml-secret keep: visible");
        log.push_line("worker", "password: pass-word");
        log.push_line("worker", "apikey : \"sk-abc\" keep=value");
        log.push_line("worker", "secret=hidden&x=1");
        let entries = log.query(&LogQuery::default());
        for secret in ["yaml-secret", "pass-word", "sk-abc", "hidden"] {
            assert!(
                entries.iter().all(|entry| !entry.raw.contains(secret)),
                "{secret} must be redacted: {entries:?}"
            );
        }
        assert!(entries[0].raw.contains("keep: visible"));
        assert!(entries[2].raw.contains("keep=value"));
        assert!(entries[3].raw.contains("x=1"));
    }

    #[test]
    fn authorization_redaction_preserves_trailing_json_fields() {
        // F-072: the old redact-to-end-of-line clobbered every field after an
        // `authorization` key. Terminate at the closing quote so later fields stay.
        let log = SessionLog::with_capacity(4);
        log.push_line(
            "api",
            r#"{"authorization":"Bearer abc123","url":"https://example.test/x","status":200}"#,
        );
        let entry = &log.query(&LogQuery::default())[0];
        assert!(!entry.raw.contains("abc123"), "raw: {}", entry.raw);
        let event = entry.event.as_ref().expect("event still parses as JSON");
        assert_eq!(
            event.get("url").and_then(Value::as_str),
            Some("https://example.test/x"),
            "trailing url field must survive: {}",
            entry.raw
        );
        assert_eq!(event.get("status").and_then(Value::as_u64), Some(200));
    }

    #[test]
    fn authorization_bare_header_still_redacts_to_end_of_line() {
        // The plain header form has no closing quote; the whole credential must
        // still be redacted (regression guard for the delimiter change).
        let log = SessionLog::with_capacity(4);
        log.push_line("worker", "GET /x\nAuthorization: Bearer abc123");
        let entries = log.query(&LogQuery::default());
        let header = entries
            .iter()
            .find(|entry| entry.raw.contains("Authorization"))
            .expect("header line present");
        assert!(!header.raw.contains("abc123"), "raw: {}", header.raw);
        assert!(header.raw.contains("Authorization: [REDACTED]"));
    }

    #[test]
    fn ring_buffer_bounds_and_after_seq_tail() {
        let log = SessionLog::with_capacity(3);
        for i in 0..5 {
            log.push_line("api", &format!("line {i}"));
        }
        let all = log.query(&LogQuery::default());
        assert_eq!(all.len(), 3, "capacity bounds to newest 3");
        assert_eq!(all[0].raw, "line 2");
        assert_eq!(all[2].raw, "line 4");

        // Tail only entries newer than seq 3.
        let tail = log.query(&LogQuery {
            after_seq: Some(3),
            ..Default::default()
        });
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].seq, 4);
    }

    #[test]
    fn routine_flood_does_not_evict_errors_or_warnings() {
        let log = SessionLog::with_capacity(3);
        let line =
            |level: &str, n: usize| json!({ "event": "e", "n": n, "level": level }).to_string();
        log.push_line("api", &line("error", 0));
        log.push_line("api", &line("warn", 1));
        for n in 2..10 {
            log.push_line("api", &line("info", n));
        }
        log.push_line("worker", &line("debug", 10));

        let errors = log.query(&LogQuery {
            level: Some("error".to_owned()),
            ..Default::default()
        });
        assert_eq!(errors.len(), 1, "error outlives the info flood");
        assert_eq!(errors[0].seq, 0);

        let warnings = log.query(&LogQuery {
            level: Some("warn".to_owned()),
            ..Default::default()
        });
        assert_eq!(warnings.len(), 1, "warning outlives the info flood");

        // The routine lane is still bounded: newest 3 of the info/debug lines.
        let all = log.query(&LogQuery::default());
        let seqs: Vec<u64> = all.iter().map(|entry| entry.seq).collect();
        assert_eq!(seqs, vec![0, 1, 8, 9, 10], "lanes merge in seq order");

        let info = log.query(&LogQuery {
            level: Some("info".to_owned()),
            ..Default::default()
        });
        assert_eq!(
            info.len(),
            2,
            "debug shares the routine lane but is filtered out"
        );

        let limited = log.query(&LogQuery {
            limit: Some(2),
            ..Default::default()
        });
        let seqs: Vec<u64> = limited.iter().map(|entry| entry.seq).collect();
        assert_eq!(seqs, vec![9, 10], "limit keeps the newest across lanes");
    }

    #[test]
    fn long_uppercase_log_line_is_searchable_without_retaining_a_folded_copy() {
        let log = SessionLog::with_capacity(2);
        let line = format!("{} needle CaFé.", "X".repeat(MAX_CACHED_SEARCH_BYTES * 4));
        log.push_line("api", &line);
        assert!(log.inner.lock().unwrap().lanes[LANE_ROUTINE][0]
            .search_text
            .is_none());
        let exact = log.query(&LogQuery {
            search: Some("NEEDLE cAFé".to_owned()),
            ..Default::default()
        });
        assert_eq!(exact.len(), 1);
        assert_eq!(exact[0].raw, line);
        assert!(log
            .query(&LogQuery {
                search: Some("needle cafÉ".to_owned()),
                ..Default::default()
            })
            .is_empty());
        assert_eq!(
            log.query(&LogQuery {
                search: Some(String::new()),
                ..Default::default()
            })
            .len(),
            1
        );
    }

    #[test]
    fn uncached_search_handles_repeated_prefixes_and_ascii_only_folding() {
        let raw = format!("{}abAC CaFé. 🪵", "ABa".repeat(2048));
        let folded = raw.to_ascii_lowercase();
        for query in ["", "abaABAC", "abaABAD", "CAFé", "cafÉ", "🪵", "🪵."] {
            assert_eq!(
                LogSearch::new(query).matches_uncached(&raw),
                folded.contains(&query.to_ascii_lowercase()),
                "{query}"
            );
        }
    }

    #[test]
    fn query_search_keeps_ascii_case_folding_and_empty_search_semantics() {
        let log = SessionLog::with_capacity(10);
        log.push_line("api", "Mixed CASE café");
        log.push_line("api", "Second line");
        let search = |query: &str| {
            log.query(&LogQuery {
                search: Some(query.to_owned()),
                ..Default::default()
            })
        };
        assert_eq!(search("mIxEd case CAFé").len(), 1);
        assert!(
            search("CAFÉ").is_empty(),
            "accented letters keep their original case"
        );
        assert_eq!(search("").len(), 2);
        assert!(search("longer than any stored line").is_empty());
    }

    #[test]
    fn query_limit_returns_newest_n_in_order() {
        // F-093: with more matches than `limit`, return exactly the newest `limit`
        // entries, still oldest→newest. Guards the reverse-take-reverse rewrite that
        // avoids cloning the whole buffer.
        let log = SessionLog::with_capacity(100);
        for i in 0..20 {
            log.push_line("api", &format!("line {i}"));
        }
        let limited = log.query(&LogQuery {
            limit: Some(3),
            ..Default::default()
        });
        assert_eq!(limited.len(), 3);
        assert_eq!(limited[0].raw, "line 17");
        assert_eq!(limited[1].raw, "line 18");
        assert_eq!(limited[2].raw, "line 19");
        // Ascending seq order preserved.
        assert!(limited[0].seq < limited[1].seq && limited[1].seq < limited[2].seq);
    }

    #[test]
    fn filters_by_source_level_and_search() {
        let log = SessionLog::with_capacity(64);
        log.push_line("api", "alpha routing");
        log.push_line("worker", "beta error happened");
        log.push_line("mlx-worker", "gamma routing");

        let by_source = log.query(&LogQuery {
            source: Some("mlx-worker".to_owned()),
            ..Default::default()
        });
        assert_eq!(by_source.len(), 1);
        assert_eq!(by_source[0].source, "mlx-worker");

        let by_level = log.query(&LogQuery {
            level: Some("error".to_owned()),
            ..Default::default()
        });
        assert_eq!(by_level.len(), 1);
        assert_eq!(by_level[0].source, "worker");

        let by_search = log.query(&LogQuery {
            search: Some("ROUTING".to_owned()),
            ..Default::default()
        });
        assert_eq!(by_search.len(), 2, "case-insensitive substring");
    }
}
