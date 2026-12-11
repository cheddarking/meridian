//! Real localhost TCP 2-hop onion loopback transport executing queries against `MRD1`.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use meridian_compress::index::MeridianIndex;

use crate::onion::{
    build_host_reply, peel_onion_layer, unwrap_client_reply, wrap_onion_query, wrap_relay_reply,
    OnionFrame, PeeledLayer, ONION_FRAME_LEN,
};

pub fn encode_search_query(vec: &[f32], tokens: &[&str], top_k: u16) -> Result<Vec<u8>, String> {
    if vec.len() > u16::MAX as usize || tokens.len() > u8::MAX as usize {
        return Err("Query vector or token count exceeds wire limit".into());
    }
    let mut out = Vec::with_capacity(6 + vec.len() * 4 + tokens.len() * 16);
    out.extend_from_slice(&top_k.to_le_bytes());
    out.extend_from_slice(&(vec.len() as u16).to_le_bytes());
    out.push(tokens.len() as u8);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for tok in tokens {
        let tb = tok.as_bytes();
        if tb.len() > 255 {
            return Err("Query token too long".into());
        }
        out.push(tb.len() as u8);
        out.extend_from_slice(tb);
    }
    Ok(out)
}

pub fn decode_search_query(bytes: &[u8]) -> Result<(Vec<f32>, Vec<String>, usize), String> {
    if bytes.len() < 5 {
        return Err("Search query payload too short".into());
    }
    let top_k = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    let dim = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
    let tok_cnt = bytes[4] as usize;
    let mut pos = 5usize;
    let vec_bytes = dim * 4;
    if bytes.len() < pos + vec_bytes {
        return Err("Truncated query vector".into());
    }
    let mut qv = Vec::with_capacity(dim);
    for _ in 0..dim {
        qv.push(f32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()));
        pos += 4;
    }
    let mut toks = Vec::with_capacity(tok_cnt);
    for _ in 0..tok_cnt {
        if pos >= bytes.len() {
            return Err("Truncated token count".into());
        }
        let tlen = bytes[pos] as usize;
        pos += 1;
        if pos + tlen > bytes.len() {
            return Err("Truncated token bytes".into());
        }
        let s = std::str::from_utf8(&bytes[pos..pos + tlen])
            .map_err(|_| "Invalid UTF-8 token".to_string())?
            .to_string();
        toks.push(s);
        pos += tlen;
    }
    if pos != bytes.len() {
        return Err("Trailing bytes in search query".into());
    }
    Ok((qv, toks, top_k))
}

pub fn encode_search_reply(doc_ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + doc_ids.len() * 4);
    out.extend_from_slice(&(doc_ids.len() as u16).to_le_bytes());
    for &id in doc_ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

pub fn decode_search_reply(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() < 2 {
        return Err("Reply too short".into());
    }
    let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
    if bytes.len() != 2 + count * 4 {
        return Err("Reply length mismatch".into());
    }
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let off = 2 + i * 4;
        ids.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
    }
    Ok(ids)
}

pub(crate) fn read_fixed_frame(stream: &mut TcpStream) -> Result<OnionFrame, String> {
    let mut buf = [0u8; ONION_FRAME_LEN];
    stream
        .read_exact(&mut buf)
        .map_err(|e| format!("TCP read exact frame failed: {e}"))?;
    OnionFrame::from_bytes(&buf)
}

pub(crate) fn write_fixed_frame(stream: &mut TcpStream, frame: &OnionFrame) -> Result<(), String> {
    stream
        .write_all(frame.as_bytes())
        .map_err(|e| format!("TCP write frame failed: {e}"))
}

#[derive(Debug, Default, Clone)]
pub struct RelayStats {
    pub frames_forwarded: usize,
    pub last_next_hop: Option<String>,
    pub all_frames_fixed_2048: bool,
}

pub struct LocalRelayServer {
    pub addr: String,
    stats: Arc<Mutex<RelayStats>>,
    handle: Option<JoinHandle<()>>,
}

impl LocalRelayServer {
    pub fn spawn(
        relay_key: [u8; 32],
        mix_jitter_ms: u64,
        max_requests: usize,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?.to_string();
        let stats = Arc::new(Mutex::new(RelayStats {
            frames_forwarded: 0,
            last_next_hop: None,
            all_frames_fixed_2048: true,
        }));
        let stats_bg = Arc::clone(&stats);

        let handle = thread::spawn(move || {
            for _ in 0..max_requests {
                let (mut inbound, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                let frame = match read_fixed_frame(&mut inbound) {
                    Ok(f) => f,
                    Err(_) => {
                        stats_bg.lock().unwrap().all_frames_fixed_2048 = false;
                        continue;
                    }
                };
                if frame.as_bytes().len() != ONION_FRAME_LEN {
                    stats_bg.lock().unwrap().all_frames_fixed_2048 = false;
                }
                let fwd_nonce = frame.nonce();
                let (next_hop, next_frame) = match peel_onion_layer(&frame, &relay_key) {
                    Ok(PeeledLayer::Forward {
                        next_hop,
                        next_frame,
                    }) => (next_hop, next_frame),
                    _ => continue,
                };
                if mix_jitter_ms > 0 {
                    thread::sleep(Duration::from_millis(mix_jitter_ms));
                }

                let mut outbound = match TcpStream::connect(&next_hop) {
                    Ok(s) => s,
                    Err(_) => continue,
                };
                if write_fixed_frame(&mut outbound, &next_frame).is_err() {
                    continue;
                }
                let inner_reply = match read_fixed_frame(&mut outbound) {
                    Ok(r) => r,
                    Err(_) => continue,
                };

                if let Ok(wrapped_reply) = wrap_relay_reply(&inner_reply, &relay_key, &fwd_nonce) {
                    if write_fixed_frame(&mut inbound, &wrapped_reply).is_ok() {
                        let mut st = stats_bg.lock().unwrap();
                        st.frames_forwarded += 1;
                        st.last_next_hop = Some(next_hop);
                    }
                }
            }
        });

        Ok(Self {
            addr,
            stats,
            handle: Some(handle),
        })
    }

    pub fn join_and_stats(mut self) -> RelayStats {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.stats.lock().unwrap().clone()
    }
}

pub struct LocalCellHostServer {
    pub addr: String,
    queries_served: Arc<Mutex<usize>>,
    handle: Option<JoinHandle<()>>,
}

impl LocalCellHostServer {
    pub fn spawn(
        index: Arc<MeridianIndex>,
        host_key: [u8; 32],
        max_requests: usize,
    ) -> std::io::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?.to_string();
        let queries_served = Arc::new(Mutex::new(0usize));
        let q_bg = Arc::clone(&queries_served);

        let handle = thread::spawn(move || {
            for _ in 0..max_requests {
                let (mut inbound, _) = match listener.accept() {
                    Ok(pair) => pair,
                    Err(_) => break,
                };
                let frame = match read_fixed_frame(&mut inbound) {
                    Ok(f) => f,
                    Err(_) => continue,
                };
                let circuit_id = frame.circuit_id();
                let fwd_nonce = frame.nonce();
                let payload = match peel_onion_layer(&frame, &host_key) {
                    Ok(PeeledLayer::Deliver { payload }) => payload,
                    _ => continue,
                };
                let (qv, toks, top_k) = match decode_search_query(&payload) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let tok_refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
                let doc_ids = index.search(&qv, &tok_refs, top_k);
                let reply_bytes = encode_search_reply(&doc_ids);

                if let Ok(reply_frame) =
                    build_host_reply(circuit_id, &host_key, &reply_bytes, &fwd_nonce)
                {
                    if write_fixed_frame(&mut inbound, &reply_frame).is_ok() {
                        *q_bg.lock().unwrap() += 1;
                    }
                }
            }
        });

        Ok(Self {
            addr,
            queries_served,
            handle: Some(handle),
        })
    }

    pub fn join_and_count(mut self) -> usize {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        *self.queries_served.lock().unwrap()
    }
}

/// Client helper: sends a 2-hop padded onion query to `entry_addr` and decrypts `doc_ids`.
#[allow(clippy::too_many_arguments)]
pub fn execute_onion_search(
    entry_addr: &str,
    circuit_id: u64,
    hops: &[(&str, [u8; 32])],
    host_key: &[u8; 32],
    query_vec: &[f32],
    query_tokens: &[&str],
    top_k: u16,
    seed: u64,
) -> Result<Vec<u32>, String> {
    let payload = encode_search_query(query_vec, query_tokens, top_k)?;
    let frame = wrap_onion_query(circuit_id, hops, host_key, &payload, seed)?;

    let mut stream = TcpStream::connect(entry_addr)
        .map_err(|e| format!("Failed connecting to entry relay {entry_addr}: {e}"))?;
    write_fixed_frame(&mut stream, &frame)?;
    let reply_frame = read_fixed_frame(&mut stream)?;

    let relay_keys: Vec<[u8; 32]> = hops.iter().map(|&(_, k)| k).collect();
    let reply_payload = unwrap_client_reply(&reply_frame, circuit_id, &relay_keys, host_key, seed)?;
    decode_search_reply(&reply_payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use meridian_compress::index::CrawlDoc;

    #[test]
    fn end_to_end_two_hop_onion_search_matches_direct_mrd1_index() {
        let dim = 64usize;
        let mut rng = 42u64;
        let mut rows = Vec::new();
        for i in 0..120usize {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let topic = i % 6;
            let mut emb = vec![0.0f32; dim];
            for (j, slot) in emb.iter_mut().enumerate() {
                z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let r = ((z >> 40) as f32) / 16777216.0 - 0.5;
                *slot = r + if (j % 6) == topic { 1.4 } else { 0.0 };
            }
            let text = format!(
                "t{topic}_alpha_{i} t{topic}_beta_{i} t{topic}_gamma_{i} t{topic}_delta_{i} t{topic}_rare_{i}"
            );
            let dom = format!("indie{i}.example");
            let url = format!("https://{dom}/p/{i}");
            rows.push((i as u32, url, dom, 0.0f32, text, emb));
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

        let qv = &rows[0].5;
        let qtoks = ["t0_beta_0", "t0_rare_0"];
        let direct_ids = reloaded.search(qv, &qtoks, 10);

        let k_r1 = [0x1A; 32];
        let k_r2 = [0x2B; 32];
        let k_host = [0x3C; 32];

        let host_srv = LocalCellHostServer::spawn(Arc::clone(&reloaded), k_host, 1).unwrap();
        let r2_srv = LocalRelayServer::spawn(k_r2, 0, 1).unwrap();
        let r1_srv = LocalRelayServer::spawn(k_r1, 0, 1).unwrap();

        let onion_ids = execute_onion_search(
            &r1_srv.addr,
            555,
            &[(&r2_srv.addr, k_r1), (&host_srv.addr, k_r2)],
            &k_host,
            qv,
            &qtoks,
            10,
            7777,
        )
        .unwrap();

        let st1 = r1_srv.join_and_stats();
        let st2 = r2_srv.join_and_stats();
        let h_cnt = host_srv.join_and_count();

        assert_eq!(onion_ids, direct_ids);
        assert!(onion_ids.contains(&0));
        assert_eq!(h_cnt, 1);
        assert_eq!(st1.frames_forwarded, 1);
        assert_eq!(st2.frames_forwarded, 1);
        assert!(st1.all_frames_fixed_2048);
        assert!(st2.all_frames_fixed_2048);
        // Privacy check: Relay 1 only knew Relay 2's address, never CellHost!
        assert_ne!(st1.last_next_hop.as_deref(), st2.last_next_hop.as_deref());
    }
}
