//! Multi-shard peer-to-peer daemon (`MeridianNode`) and encrypted onion Shard RPC (`MNET` v1).

use std::collections::{HashMap, HashSet};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use meridian_compress::index::MeridianIndex;

use crate::onion::{
    build_host_reply, peel_onion_layer, unwrap_client_reply, wrap_onion_query, wrap_relay_reply,
    PeeledLayer, ONION_BODY_LEN, ONION_FRAME_LEN, RELAY_STEP_OVERHEAD,
};
use crate::transport::{read_fixed_frame, write_fixed_frame};

pub const RPC_OP_SHARD_SEARCH: u8 = 0x01;
pub const RPC_OP_PING: u8 = 0x02;
pub const RPC_OP_DELTA_INGEST: u8 = 0x03;

pub const RPC_STATUS_OK: u8 = 0x00;
pub const RPC_STATUS_NOT_HOSTED: u8 = 0x01;

pub const MAX_TWO_HOP_QUERY_BYTES: usize = ONION_BODY_LEN - 3 - 2 * RELAY_STEP_OVERHEAD; // 1,797 B
pub const MAX_SHARD_REPLY_DOC_IDS: usize = (ONION_BODY_LEN - 18 - 3) / 4; // 494
pub const MAX_HOT_DELTAS_PER_SHARD: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub struct HotDeltaEntry {
    pub doc_id: u32,
    pub published_ts: u64,
    pub authority: f32,
    pub mdl: f32,
    pub embedding: Vec<f32>,
    pub tokens: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodePingStats {
    pub peer_id: u64,
    pub shards_loaded: u16,
    pub queries_served: u64,
    pub frames_relayed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShardSearchError {
    NotHosted(u16),
    Network(String),
    Protocol(String),
}

impl std::fmt::Display for ShardSearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShardSearchError::NotHosted(sid) => write!(f, "Shard {sid} not hosted on peer"),
            ShardSearchError::Network(msg) => write!(f, "Network error: {msg}"),
            ShardSearchError::Protocol(msg) => write!(f, "Protocol error: {msg}"),
        }
    }
}

fn collect_bounded_tokens<'a>(
    tokens: &[&'a str],
    base_bytes: usize,
    max_bytes: usize,
) -> (Vec<&'a [u8]>, usize) {
    let mut kept: Vec<&'a [u8]> = Vec::new();
    let mut total_bytes = base_bytes;
    for &tok in tokens {
        if kept.len() >= u8::MAX as usize {
            break;
        }
        let tb = tok.as_bytes();
        if tb.is_empty() || tb.len() > u8::MAX as usize {
            continue;
        }
        if total_bytes + 1 + tb.len() > max_bytes {
            break;
        }
        total_bytes += 1 + tb.len();
        kept.push(tb);
    }
    (kept, total_bytes)
}

fn decode_vec_and_tokens(
    bytes: &[u8],
    pos: &mut usize,
    dim: usize,
    tok_cnt: usize,
) -> Result<(Vec<f32>, Vec<String>), String> {
    let vec_bytes = dim * 4;
    if bytes.len() < *pos + vec_bytes {
        return Err("Truncated vector payload".into());
    }
    let mut qv = Vec::with_capacity(dim);
    for _ in 0..dim {
        qv.push(f32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap()));
        *pos += 4;
    }
    let mut toks = Vec::with_capacity(tok_cnt);
    for _ in 0..tok_cnt {
        if *pos >= bytes.len() {
            return Err("Truncated token count".into());
        }
        let tlen = bytes[*pos] as usize;
        *pos += 1;
        if *pos + tlen > bytes.len() {
            return Err("Truncated token bytes".into());
        }
        let s = std::str::from_utf8(&bytes[*pos..*pos + tlen])
            .map_err(|_| "Invalid UTF-8 RPC token".to_string())?
            .to_string();
        toks.push(s);
        *pos += tlen;
    }
    if *pos != bytes.len() {
        return Err("Trailing bytes in RPC payload".into());
    }
    Ok((qv, toks))
}

pub fn encode_shard_search_query(
    shard_id: u16,
    vec: &[f32],
    tokens: &[&str],
    top_k: u16,
) -> Result<Vec<u8>, String> {
    if vec.len() > u16::MAX as usize {
        return Err("Query vector exceeds wire limit".into());
    }
    let header_and_vec = 8 + vec.len() * 4;
    if header_and_vec > MAX_TWO_HOP_QUERY_BYTES {
        return Err(format!(
            "Query vector ({header_and_vec} B) exceeds 2-hop onion capacity ({MAX_TWO_HOP_QUERY_BYTES} B)"
        ));
    }

    let capped_k = top_k.min(MAX_SHARD_REPLY_DOC_IDS as u16);
    let (kept_tokens, total_bytes) =
        collect_bounded_tokens(tokens, header_and_vec, MAX_TWO_HOP_QUERY_BYTES);

    let mut out = Vec::with_capacity(total_bytes);
    out.push(RPC_OP_SHARD_SEARCH);
    out.extend_from_slice(&shard_id.to_le_bytes());
    out.extend_from_slice(&capped_k.to_le_bytes());
    out.extend_from_slice(&(vec.len() as u16).to_le_bytes());
    out.push(kept_tokens.len() as u8);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for tb in kept_tokens {
        out.push(tb.len() as u8);
        out.extend_from_slice(tb);
    }
    Ok(out)
}

pub fn decode_shard_search_query(bytes: &[u8]) -> Result<(u16, Vec<f32>, Vec<String>, usize), String> {
    if bytes.len() < 8 {
        return Err("Shard search payload too short".into());
    }
    if bytes[0] != RPC_OP_SHARD_SEARCH {
        return Err(format!("Unexpected RPC opcode {:#x}", bytes[0]));
    }
    let shard_id = u16::from_le_bytes([bytes[1], bytes[2]]);
    let top_k = u16::from_le_bytes([bytes[3], bytes[4]]) as usize;
    let dim = u16::from_le_bytes([bytes[5], bytes[6]]) as usize;
    let tok_cnt = bytes[7] as usize;
    let mut pos = 8usize;
    let (qv, toks) = decode_vec_and_tokens(bytes, &mut pos, dim, tok_cnt)?;
    Ok((shard_id, qv, toks, top_k))
}

#[allow(clippy::too_many_arguments)]
pub fn encode_delta_ingest_payload(
    shard_id: u16,
    doc_id: u32,
    published_ts: u64,
    authority: f32,
    mdl: f32,
    vec: &[f32],
    tokens: &[&str],
) -> Result<Vec<u8>, String> {
    if vec.len() > u16::MAX as usize {
        return Err("Delta embedding exceeds wire limit".into());
    }
    let header_and_vec = 20 + vec.len() * 4;
    if header_and_vec > MAX_TWO_HOP_QUERY_BYTES {
        return Err(format!(
            "Delta payload ({header_and_vec} B) exceeds 2-hop onion capacity ({MAX_TWO_HOP_QUERY_BYTES} B)"
        ));
    }
    let (kept_tokens, total_bytes) =
        collect_bounded_tokens(tokens, header_and_vec, MAX_TWO_HOP_QUERY_BYTES);
    let auth_u8 = (authority.clamp(0.0, 1.0) * 255.0).round() as u8;
    let mdl_u8 = (mdl.clamp(0.0, 1.0) * 255.0).round() as u8;

    let mut out = Vec::with_capacity(total_bytes);
    out.push(RPC_OP_DELTA_INGEST);
    out.extend_from_slice(&shard_id.to_le_bytes());
    out.extend_from_slice(&doc_id.to_le_bytes());
    out.extend_from_slice(&published_ts.to_le_bytes());
    out.push(auth_u8);
    out.push(mdl_u8);
    out.extend_from_slice(&(vec.len() as u16).to_le_bytes());
    out.push(kept_tokens.len() as u8);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for tb in kept_tokens {
        out.push(tb.len() as u8);
        out.extend_from_slice(tb);
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
pub fn decode_delta_ingest_payload(
    bytes: &[u8],
) -> Result<(u16, HotDeltaEntry), String> {
    if bytes.len() < 20 {
        return Err("Delta ingest payload too short".into());
    }
    if bytes[0] != RPC_OP_DELTA_INGEST {
        return Err(format!("Unexpected delta RPC opcode {:#x}", bytes[0]));
    }
    let shard_id = u16::from_le_bytes([bytes[1], bytes[2]]);
    let doc_id = u32::from_le_bytes(bytes[3..7].try_into().unwrap());
    let published_ts = u64::from_le_bytes(bytes[7..15].try_into().unwrap());
    let authority = (bytes[15] as f32) / 255.0;
    let mdl = (bytes[16] as f32) / 255.0;
    let dim = u16::from_le_bytes([bytes[17], bytes[18]]) as usize;
    let tok_cnt = bytes[19] as usize;
    let mut pos = 20usize;
    let (raw_vec, toks) = decode_vec_and_tokens(bytes, &mut pos, dim, tok_cnt)?;
    let norm = raw_vec
        .iter()
        .map(|&x| x * x)
        .sum::<f32>()
        .sqrt()
        .max(1e-12);
    let embedding: Vec<f32> = raw_vec.into_iter().map(|x| x / norm).collect();
    let tokens: Vec<String> = toks.into_iter().map(|t| t.to_ascii_lowercase()).collect();
    Ok((
        shard_id,
        HotDeltaEntry {
            doc_id,
            published_ts,
            authority,
            mdl,
            embedding,
            tokens,
        },
    ))
}

pub fn encode_delta_ingest_reply(status: u8, shard_delta_count: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(5);
    out.push(status);
    out.extend_from_slice(&shard_delta_count.to_le_bytes());
    out
}

pub fn decode_delta_ingest_reply(bytes: &[u8]) -> Result<(u8, u32), String> {
    if bytes.len() != 5 {
        return Err("Invalid delta ingest reply length".into());
    }
    Ok((
        bytes[0],
        u32::from_le_bytes(bytes[1..5].try_into().unwrap()),
    ))
}

pub fn encode_shard_search_reply(status: u8, doc_ids: &[u32]) -> Vec<u8> {
    let capped = &doc_ids[..doc_ids.len().min(MAX_SHARD_REPLY_DOC_IDS)];
    let mut out = Vec::with_capacity(3 + capped.len() * 4);
    out.push(status);
    out.extend_from_slice(&(capped.len() as u16).to_le_bytes());
    for &did in capped {
        out.extend_from_slice(&did.to_le_bytes());
    }
    out
}

pub fn decode_shard_search_reply(bytes: &[u8]) -> Result<(u8, Vec<u32>), String> {
    if bytes.len() < 3 {
        return Err("Shard search reply too short".into());
    }
    let status = bytes[0];
    let count = u16::from_le_bytes([bytes[1], bytes[2]]) as usize;
    if bytes.len() != 3 + count * 4 {
        return Err("Shard search reply length mismatch".into());
    }
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let off = 3 + i * 4;
        ids.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
    }
    Ok((status, ids))
}

pub fn encode_ping_reply(stats: &NodePingStats) -> Vec<u8> {
    let mut out = Vec::with_capacity(27);
    out.push(RPC_OP_PING);
    out.extend_from_slice(&stats.peer_id.to_le_bytes());
    out.extend_from_slice(&stats.shards_loaded.to_le_bytes());
    out.extend_from_slice(&stats.queries_served.to_le_bytes());
    out.extend_from_slice(&stats.frames_relayed.to_le_bytes());
    out
}

pub fn decode_ping_reply(bytes: &[u8]) -> Result<NodePingStats, String> {
    if bytes.len() != 27 || bytes[0] != RPC_OP_PING {
        return Err("Invalid ping reply payload".into());
    }
    Ok(NodePingStats {
        peer_id: u64::from_le_bytes(bytes[1..9].try_into().unwrap()),
        shards_loaded: u16::from_le_bytes(bytes[9..11].try_into().unwrap()),
        queries_served: u64::from_le_bytes(bytes[11..19].try_into().unwrap()),
        frames_relayed: u64::from_le_bytes(bytes[19..27].try_into().unwrap()),
    })
}

struct NodeCounters {
    queries_served: AtomicU64,
    frames_relayed: AtomicU64,
}

fn resolve_socket_addr(addr_str: &str) -> Result<SocketAddr, String> {
    if let Ok(addr) = addr_str.parse::<SocketAddr>() {
        return Ok(addr);
    }
    let mut resolved = addr_str
        .to_socket_addrs()
        .map_err(|e| format!("Failed resolving address {addr_str}: {e}"))?;
    resolved
        .next()
        .ok_or_else(|| format!("Empty address resolution for {addr_str}"))
}

fn connect_with_timeout(addr_str: &str, timeout: Duration) -> Result<TcpStream, String> {
    let sock_addr = resolve_socket_addr(addr_str)?;
    let stream = TcpStream::connect_timeout(&sock_addr, timeout)
        .map_err(|e| format!("TCP connect failed for {addr_str}: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    Ok(stream)
}

#[allow(clippy::too_many_arguments)]
fn handle_node_connection(
    mut inbound: TcpStream,
    peer_id: u64,
    node_key: [u8; 32],
    shards: Arc<HashMap<u16, Arc<MeridianIndex>>>,
    hot_deltas: Arc<RwLock<HashMap<u16, Vec<HotDeltaEntry>>>>,
    counters: Arc<NodeCounters>,
    mix_jitter_ms: u64,
    allow_public_relays: bool,
) {
    let frame = match read_fixed_frame(&mut inbound) {
        Ok(f) => f,
        Err(_) => return,
    };
    if frame.as_bytes().len() != ONION_FRAME_LEN {
        return;
    }

    let circuit_id = frame.circuit_id();
    let fwd_nonce = frame.nonce();

    match peel_onion_layer(&frame, &node_key) {
        Ok(PeeledLayer::Forward {
            next_hop,
            next_frame,
        }) => {
            let Ok(next_sock) = resolve_socket_addr(&next_hop) else {
                return;
            };
            if !next_sock.ip().is_loopback() && !allow_public_relays {
                return;
            }
            if mix_jitter_ms > 0 {
                thread::sleep(Duration::from_millis(mix_jitter_ms));
            }
            let Ok(mut outbound) = TcpStream::connect_timeout(&next_sock, Duration::from_secs(2))
            else {
                return;
            };
            let _ = outbound.set_read_timeout(Some(Duration::from_secs(5)));
            let _ = outbound.set_write_timeout(Some(Duration::from_secs(5)));
            if write_fixed_frame(&mut outbound, &next_frame).is_err() {
                return;
            }
            let Ok(inner_reply) = read_fixed_frame(&mut outbound) else {
                return;
            };
            if let Ok(wrapped_reply) = wrap_relay_reply(&inner_reply, &node_key, &fwd_nonce) {
                if write_fixed_frame(&mut inbound, &wrapped_reply).is_ok() {
                    counters.frames_relayed.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        Ok(PeeledLayer::Deliver { payload }) => {
            let Some(&op) = payload.first() else {
                return;
            };
            let reply_bytes = match op {
                RPC_OP_SHARD_SEARCH => {
                    let Ok((shard_id, qv, toks, top_k)) = decode_shard_search_query(&payload)
                    else {
                        return;
                    };
                    if let Some(idx) = shards.get(&shard_id) {
                        let tok_refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
                        let eff_k = top_k.min(MAX_SHARD_REPLY_DOC_IDS);
                        let static_ids = idx.search(&qv, &tok_refs, eff_k);

                        let mut hot_scored: Vec<(f32, u64, u32)> = Vec::new();
                        if let Ok(guard) = hot_deltas.read() {
                            if let Some(entries) = guard.get(&shard_id) {
                                if !entries.is_empty() && !qv.is_empty() {
                                    let qn = qv
                                        .iter()
                                        .map(|&x| x * x)
                                        .sum::<f32>()
                                        .sqrt()
                                        .max(1e-12);
                                    let q_unit: Vec<f32> = qv.iter().map(|&x| x / qn).collect();
                                    let mut q_lower: Vec<String> =
                                        toks.iter().map(|t| t.to_ascii_lowercase()).collect();
                                    q_lower.sort();
                                    q_lower.dedup();
                                    for entry in entries {
                                        if entry.embedding.len() != q_unit.len() {
                                            continue;
                                        }
                                        let cos: f32 = q_unit
                                            .iter()
                                            .zip(entry.embedding.iter())
                                            .map(|(&a, &b)| a * b)
                                            .sum();
                                        let tok_hits = q_lower
                                            .iter()
                                            .filter(|t| entry.tokens.contains(t))
                                            .count()
                                            .min(4);
                                        let score = cos + 0.08 * (tok_hits as f32);
                                        if score >= 0.42 {
                                            hot_scored.push((
                                                score,
                                                entry.published_ts,
                                                entry.doc_id,
                                            ));
                                        }
                                    }
                                }
                            }
                        }

                        let doc_ids = if hot_scored.is_empty() {
                            static_ids
                        } else {
                            hot_scored.sort_by(|a, b| {
                                b.0.total_cmp(&a.0).then_with(|| b.1.cmp(&a.1))
                            });
                            let mut merged = Vec::with_capacity(eff_k);
                            let mut seen = HashSet::with_capacity(eff_k);
                            for (_, _, did) in hot_scored.into_iter().take(16) {
                                if merged.len() >= eff_k {
                                    break;
                                }
                                if seen.insert(did) {
                                    merged.push(did);
                                }
                            }
                            for did in static_ids {
                                if merged.len() >= eff_k {
                                    break;
                                }
                                if seen.insert(did) {
                                    merged.push(did);
                                }
                            }
                            merged
                        };

                        counters.queries_served.fetch_add(1, Ordering::Relaxed);
                        encode_shard_search_reply(RPC_STATUS_OK, &doc_ids)
                    } else {
                        encode_shard_search_reply(RPC_STATUS_NOT_HOSTED, &[])
                    }
                }
                RPC_OP_DELTA_INGEST => {
                    let Ok((shard_id, entry)) = decode_delta_ingest_payload(&payload) else {
                        return;
                    };
                    if !shards.contains_key(&shard_id) {
                        encode_delta_ingest_reply(RPC_STATUS_NOT_HOSTED, 0)
                    } else if let Ok(mut guard) = hot_deltas.write() {
                        let list = guard.entry(shard_id).or_default();
                        if let Some(pos) = list.iter().position(|e| e.doc_id == entry.doc_id) {
                            list[pos] = entry;
                        } else {
                            if list.len() >= MAX_HOT_DELTAS_PER_SHARD {
                                list.remove(0);
                            }
                            list.push(entry);
                        }
                        encode_delta_ingest_reply(RPC_STATUS_OK, list.len() as u32)
                    } else {
                        return;
                    }
                }
                RPC_OP_PING => encode_ping_reply(&NodePingStats {
                    peer_id,
                    shards_loaded: shards.len() as u16,
                    queries_served: counters.queries_served.load(Ordering::Relaxed),
                    frames_relayed: counters.frames_relayed.load(Ordering::Relaxed),
                }),
                _ => return,
            };
            if let Ok(reply_frame) =
                build_host_reply(circuit_id, &node_key, &reply_bytes, &fwd_nonce)
            {
                let _ = write_fixed_frame(&mut inbound, &reply_frame);
            }
        }
        Err(_) => {}
    }
}

/// Concurrent P2P peer node daemon handling both onion relays and hosted MRD shards.
pub struct MeridianNode {
    addr: String,
    peer_id: u64,
    shards_loaded: u16,
    stop: Arc<AtomicBool>,
    counters: Arc<NodeCounters>,
    handle: Option<JoinHandle<()>>,
}

impl MeridianNode {
    pub fn spawn(
        peer_id: u64,
        bind_addr: &str,
        node_key: [u8; 32],
        shards: HashMap<u16, Arc<MeridianIndex>>,
        mix_jitter_ms: u64,
        allow_public_relays: bool,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind(bind_addr)?;
        listener.set_nonblocking(true)?;
        let addr = listener.local_addr()?.to_string();
        let shards_loaded = shards.len() as u16;
        let shards_arc = Arc::new(shards);
        let hot_deltas: Arc<RwLock<HashMap<u16, Vec<HotDeltaEntry>>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let counters = Arc::new(NodeCounters {
            queries_served: AtomicU64::new(0),
            frames_relayed: AtomicU64::new(0),
        });
        let counters_bg = Arc::clone(&counters);

        let handle = thread::spawn(move || loop {
            if stop_bg.load(Ordering::Relaxed) {
                break;
            }
            match listener.accept() {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                    let sh = Arc::clone(&shards_arc);
                    let hd = Arc::clone(&hot_deltas);
                    let cnt = Arc::clone(&counters_bg);
                    thread::spawn(move || {
                        handle_node_connection(
                            stream,
                            peer_id,
                            node_key,
                            sh,
                            hd,
                            cnt,
                            mix_jitter_ms,
                            allow_public_relays,
                        );
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(20));
                }
                Err(_) => {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            }
        });

        Ok(Self {
            addr,
            peer_id,
            shards_loaded,
            stop,
            counters,
            handle: Some(handle),
        })
    }

    pub fn addr(&self) -> &str {
        &self.addr
    }

    pub fn stats(&self) -> NodePingStats {
        NodePingStats {
            peer_id: self.peer_id,
            shards_loaded: self.shards_loaded,
            queries_served: self.counters.queries_served.load(Ordering::Relaxed),
            frames_relayed: self.counters.frames_relayed.load(Ordering::Relaxed),
        }
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for MeridianNode {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn send_onion_rpc(
    entry_addr: &str,
    circuit_id: u64,
    hops: &[(&str, [u8; 32])],
    host_key: &[u8; 32],
    payload: &[u8],
    seed: u64,
    timeout_ms: u64,
) -> Result<Vec<u8>, ShardSearchError> {
    let frame = wrap_onion_query(circuit_id, hops, host_key, payload, seed)
        .map_err(ShardSearchError::Protocol)?;
    let timeout = Duration::from_millis(timeout_ms.max(100));
    let mut stream =
        connect_with_timeout(entry_addr, timeout).map_err(ShardSearchError::Network)?;
    write_fixed_frame(&mut stream, &frame).map_err(ShardSearchError::Network)?;
    let reply_frame = read_fixed_frame(&mut stream).map_err(ShardSearchError::Network)?;
    let relay_keys: Vec<[u8; 32]> = hops.iter().map(|&(_, k)| k).collect();
    unwrap_client_reply(&reply_frame, circuit_id, &relay_keys, host_key, seed)
        .map_err(ShardSearchError::Protocol)
}

/// Execute a 0..2-hop encrypted shard query against a peer node.
#[allow(clippy::too_many_arguments)]
pub fn execute_onion_shard_search(
    entry_addr: &str,
    circuit_id: u64,
    hops: &[(&str, [u8; 32])],
    host_key: &[u8; 32],
    shard_id: u16,
    query_vec: &[f32],
    query_tokens: &[&str],
    top_k: u16,
    seed: u64,
    timeout_ms: u64,
) -> Result<Vec<u32>, ShardSearchError> {
    let payload = encode_shard_search_query(shard_id, query_vec, query_tokens, top_k)
        .map_err(ShardSearchError::Protocol)?;
    let reply = send_onion_rpc(
        entry_addr, circuit_id, hops, host_key, &payload, seed, timeout_ms,
    )?;
    let (status, doc_ids) =
        decode_shard_search_reply(&reply).map_err(ShardSearchError::Protocol)?;
    match status {
        RPC_STATUS_OK => Ok(doc_ids),
        RPC_STATUS_NOT_HOSTED => Err(ShardSearchError::NotHosted(shard_id)),
        other => Err(ShardSearchError::Protocol(format!(
            "Unknown shard RPC reply status: {other}"
        ))),
    }
}

/// Send a 0..2-hop encrypted hot-delta ingest frame into a hosting node's ring buffer.
#[allow(clippy::too_many_arguments)]
pub fn execute_onion_delta_ingest(
    entry_addr: &str,
    circuit_id: u64,
    hops: &[(&str, [u8; 32])],
    host_key: &[u8; 32],
    shard_id: u16,
    doc_id: u32,
    published_ts: u64,
    authority: f32,
    mdl: f32,
    embedding: &[f32],
    tokens: &[&str],
    seed: u64,
    timeout_ms: u64,
) -> Result<u32, ShardSearchError> {
    let payload = encode_delta_ingest_payload(
        shard_id,
        doc_id,
        published_ts,
        authority,
        mdl,
        embedding,
        tokens,
    )
    .map_err(ShardSearchError::Protocol)?;
    let reply = send_onion_rpc(
        entry_addr, circuit_id, hops, host_key, &payload, seed, timeout_ms,
    )?;
    let (status, cnt) =
        decode_delta_ingest_reply(&reply).map_err(ShardSearchError::Protocol)?;
    match status {
        RPC_STATUS_OK => Ok(cnt),
        RPC_STATUS_NOT_HOSTED => Err(ShardSearchError::NotHosted(shard_id)),
        other => Err(ShardSearchError::Protocol(format!(
            "Unknown delta ingest RPC reply status: {other}"
        ))),
    }
}

/// Send a 0..2-hop encrypted ping querying live node shard/relay counters.
pub fn execute_onion_ping(
    entry_addr: &str,
    circuit_id: u64,
    hops: &[(&str, [u8; 32])],
    host_key: &[u8; 32],
    seed: u64,
    timeout_ms: u64,
) -> Result<NodePingStats, String> {
    let reply = send_onion_rpc(
        entry_addr,
        circuit_id,
        hops,
        host_key,
        &[RPC_OP_PING],
        seed,
        timeout_ms,
    )
    .map_err(|e| e.to_string())?;
    decode_ping_reply(&reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use meridian_compress::index::CrawlDoc;

    fn build_sample_shard(seed_offset: u32) -> (Arc<MeridianIndex>, Vec<f32>, Vec<String>) {
        let dim = 64usize;
        let mut rng = 100u64 + seed_offset as u64;
        let mut rows = Vec::new();
        for i in 0..80usize {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let topic = i % 4;
            let mut emb = vec![0.0f32; dim];
            for (j, slot) in emb.iter_mut().enumerate() {
                z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let r = ((z >> 40) as f32) / 16777216.0 - 0.5;
                *slot = r + if (j % 4) == topic { 1.4 } else { 0.0 };
            }
            let doc_id = seed_offset + (i as u32);
            let text = format!(
                "shard{seed_offset}_topic{topic}_alpha_{doc_id} unique_{doc_id} primary_signal_{doc_id}"
            );
            let dom = format!("indie{doc_id}.example");
            let url = format!("https://{dom}/p/{doc_id}");
            rows.push((doc_id, url, dom, 0.0f32, text, emb));
        }
        let docs: Vec<CrawlDoc<'_>> = rows
            .iter()
            .map(|r| CrawlDoc {
                doc_id: r.0,
                url: &r.1,
                domain: &r.2,
                authority: r.3,
                text: &r.4,
                embedding: &r.5,
            })
            .collect();
        let idx = MeridianIndex::build(&docs, dim, None).unwrap();
        let blob = idx.serialize().unwrap();
        let reloaded = Arc::new(MeridianIndex::deserialize(&blob).unwrap());
        let qv = rows[0].5.clone();
        let toks = vec![
            format!("shard{seed_offset}_topic0_alpha_{seed_offset}"),
            format!("unique_{seed_offset}"),
        ];
        (reloaded, qv, toks)
    }

    #[test]
    fn multi_node_two_hop_shard_search_and_ping_match_direct_index() {
        let (shard3, qv, toks) = build_sample_shard(1000);
        let tok_refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let direct_ids = shard3.search(&qv, &tok_refs, 10);

        let k_r1 = [0x11; 32];
        let k_r2 = [0x22; 32];
        let k_host = [0x33; 32];

        let mut host_shards = HashMap::new();
        host_shards.insert(3u16, Arc::clone(&shard3));

        let mut host =
            MeridianNode::spawn(300, "127.0.0.1:0", k_host, host_shards, 0, false).unwrap();
        let mut r2 =
            MeridianNode::spawn(200, "127.0.0.1:0", k_r2, HashMap::new(), 0, false).unwrap();
        let mut r1 =
            MeridianNode::spawn(100, "127.0.0.1:0", k_r1, HashMap::new(), 0, false).unwrap();

        let hops = [(r2.addr(), k_r1), (host.addr(), k_r2)];
        let got_ids =
            execute_onion_shard_search(r1.addr(), 42, &hops, &k_host, 3, &qv, &tok_refs, 10, 99, 2000)
                .unwrap();
        assert_eq!(got_ids, direct_ids);
        assert!(got_ids.contains(&1000));

        // Asking host for an unhosted shard ID returns ShardSearchError::NotHosted
        let err =
            execute_onion_shard_search(r1.addr(), 43, &hops, &k_host, 7, &qv, &tok_refs, 10, 101, 2000)
                .unwrap_err();
        assert_eq!(err, ShardSearchError::NotHosted(7));

        // Encrypted 2-hop ping verifies relay counters vs host query counters
        let ping = execute_onion_ping(r1.addr(), 44, &hops, &k_host, 102, 2000).unwrap();
        assert_eq!(ping.peer_id, 300);
        assert_eq!(ping.shards_loaded, 1);
        assert_eq!(ping.queries_served, 1);

        assert_eq!(r1.stats().frames_relayed, 3);
        assert_eq!(r1.stats().queries_served, 0);
        assert_eq!(r2.stats().frames_relayed, 3);
        assert_eq!(r2.stats().queries_served, 0);

        r1.shutdown();
        r2.shutdown();
        host.shutdown();
    }

    #[test]
    fn multi_node_failover_survives_primary_replica_shutdown() {
        let (shard0, qv, toks) = build_sample_shard(2000);
        let tok_refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let direct_ids = shard0.search(&qv, &tok_refs, 8);

        let k_r1 = [0x41; 32];
        let k_r2 = [0x42; 32];
        let k_p1 = [0x43; 32];
        let k_p2 = [0x44; 32];

        let mut map1 = HashMap::new();
        map1.insert(0u16, Arc::clone(&shard0));
        let mut map2 = HashMap::new();
        map2.insert(0u16, Arc::clone(&shard0));

        let mut primary = MeridianNode::spawn(1, "127.0.0.1:0", k_p1, map1, 0, false).unwrap();
        let mut backup = MeridianNode::spawn(2, "127.0.0.1:0", k_p2, map2, 0, false).unwrap();
        let mut r1 =
            MeridianNode::spawn(3, "127.0.0.1:0", k_r1, HashMap::new(), 0, false).unwrap();
        let mut r2 =
            MeridianNode::spawn(4, "127.0.0.1:0", k_r2, HashMap::new(), 0, false).unwrap();

        let primary_addr = primary.addr().to_string();
        primary.shutdown();

        let failed = execute_onion_shard_search(
            r1.addr(),
            10,
            &[(r2.addr(), k_r1), (&primary_addr, k_r2)],
            &k_p1,
            0,
            &qv,
            &tok_refs,
            8,
            501,
            1000,
        );
        assert!(matches!(failed, Err(ShardSearchError::Network(_))));

        // Failover seamlessly reaches backup replica through 2-hop relays
        let recovered = execute_onion_shard_search(
            r1.addr(),
            11,
            &[(r2.addr(), k_r1), (backup.addr(), k_r2)],
            &k_p2,
            0,
            &qv,
            &tok_refs,
            8,
            502,
            2000,
        )
        .unwrap();
        assert_eq!(recovered, direct_ids);

        r1.shutdown();
        r2.shutdown();
        backup.shutdown();
    }

    #[test]
    fn multi_node_live_hot_delta_ingest_and_two_hop_search() {
        let (shard0, qv, toks) = build_sample_shard(3000);
        let tok_refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let k_r1 = [0x51; 32];
        let k_r2 = [0x52; 32];
        let k_host = [0x53; 32];

        let mut host_shards = HashMap::new();
        host_shards.insert(0u16, Arc::clone(&shard0));

        let mut host =
            MeridianNode::spawn(10, "127.0.0.1:0", k_host, host_shards, 0, false).unwrap();
        let mut r2 =
            MeridianNode::spawn(20, "127.0.0.1:0", k_r2, HashMap::new(), 0, false).unwrap();
        let mut r1 =
            MeridianNode::spawn(30, "127.0.0.1:0", k_r1, HashMap::new(), 0, false).unwrap();

        let hops = [(r2.addr(), k_r1), (host.addr(), k_r2)];
        let delta_id = 100_000_001u32;
        let cnt = execute_onion_delta_ingest(
            r1.addr(),
            71,
            &hops,
            &k_host,
            0,
            delta_id,
            1_770_000_000,
            0.75,
            0.85,
            &qv,
            &["ovarian", "cancer", "2026"],
            901,
            2000,
        )
        .unwrap();
        assert_eq!(cnt, 1);

        let ids = execute_onion_shard_search(
            r1.addr(),
            72,
            &hops,
            &k_host,
            0,
            &qv,
            &tok_refs,
            10,
            902,
            2000,
        )
        .unwrap();
        assert_eq!(ids.first().copied(), Some(delta_id));

        r1.shutdown();
        r2.shutdown();
        host.shutdown();
    }
}
