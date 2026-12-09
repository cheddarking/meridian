//! Oblivious 2-hop onion route planning and fixed-2,048-byte Sphinx-style framing (`MNET` v1).
//!
//! Cryptographic boundary: Uses zero-dependency RFC 7693 BLAKE2b-CTR + Encrypt-then-MAC
//! as the deterministic symmetric layer inside Phase B, separated cleanly so X25519 / QUIC
//! TLS 1.3 session key derivation drops in without changing frame layout or APIs.

use meridian_compress::crypto::blake2b;

pub const ONION_MAGIC: &[u8; 4] = b"MNET";
pub const ONION_VERSION: u8 = 1;
pub const FRAME_KIND_FORWARD: u8 = 1;
pub const FRAME_KIND_REPLY: u8 = 2;

pub const ONION_HEADER_LEN: usize = 48;
pub const ONION_BODY_LEN: usize = 2000;
pub const ONION_FRAME_LEN: usize = ONION_HEADER_LEN + ONION_BODY_LEN; // 2,048 bytes exact
pub const RELAY_STEP_OVERHEAD: usize = 100;

const STEP_TAG_FORWARD: u8 = 0x01;
const STEP_TAG_DELIVER: u8 = 0x02;

#[inline(always)]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn rand_bounded(state: &mut u64, upper: usize) -> usize {
    if upper <= 1 {
        return 0;
    }
    (splitmix64_next(state) % (upper as u64)) as usize
}

#[inline(always)]
fn rand_f64(state: &mut u64) -> f64 {
    let bits = splitmix64_next(state) >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Plan `/16`-subnet-diverse multi-hop relays and decoy cell fetches for `Q` queries.
/// Returns `(hop_peer_indices[Q * relay_hops], fetch_cells[Q * (k_real + decoy)], is_real_cell[...])`.
#[allow(clippy::too_many_arguments)]
pub fn plan_oblivious_routes_batch(
    online_peer_indices: &[i64],
    peer_subnets: &[u64],
    num_cells: usize,
    user_peer_indices: &[i64],
    query_target_cells: &[i64],
    k_real: usize,
    relay_hops: usize,
    subnet_diverse: bool,
    decoy_cells: usize,
    seed: u64,
) -> (Vec<i64>, Vec<i64>, Vec<u8>) {
    let q_n = user_peer_indices.len();
    let n_fetch = k_real + decoy_cells;
    let mut hop_peers = vec![-1i64; q_n * relay_hops];
    let mut fetch_cells = vec![0i64; q_n * n_fetch];
    let mut is_real = vec![0u8; q_n * n_fetch];
    if q_n == 0 {
        return (hop_peers, fetch_cells, is_real);
    }
    assert_eq!(query_target_cells.len(), q_n * k_real);

    let mut rng_state = seed ^ 0x517C_C1B7_2722_0A95;

    if relay_hops > 0 && !online_peer_indices.is_empty() {
        if subnet_diverse {
            // Group online peers by /16 subnet once
            let mut pairs: Vec<(u64, usize, i64)> = online_peer_indices
                .iter()
                .enumerate()
                .map(|(ord, &p_idx)| (peer_subnets[p_idx as usize], ord, p_idx))
                .collect();
            pairs.sort_by_key(|&(sub, ord, _)| (sub, ord));

            let mut sorted_idx = Vec::with_capacity(pairs.len());
            let mut u_subs = Vec::new();
            let mut starts = Vec::new();
            let mut ends = Vec::new();
            let mut cur_sub = pairs[0].0;
            u_subs.push(cur_sub);
            starts.push(0);
            for (pos, &(sub, _, p_idx)) in pairs.iter().enumerate() {
                sorted_idx.push(p_idx);
                if sub != cur_sub {
                    ends.push(pos);
                    cur_sub = sub;
                    u_subs.push(cur_sub);
                    starts.push(pos);
                }
            }
            ends.push(sorted_idx.len());
            let n_u = u_subs.len();

            let mut chosen_subs = vec![0usize; relay_hops];
            for q_i in 0..q_n {
                for slot in 0..relay_hops {
                    let mut pick = rand_bounded(&mut rng_state, n_u);
                    if n_u > relay_hops {
                        let mut attempts = 0usize;
                        while attempts < 64 && chosen_subs[..slot].contains(&pick) {
                            pick = rand_bounded(&mut rng_state, n_u);
                            attempts += 1;
                        }
                        if chosen_subs[..slot].contains(&pick) {
                            while chosen_subs[..slot].contains(&pick) {
                                pick = (pick + 1) % n_u;
                            }
                        }
                    }
                    chosen_subs[slot] = pick;
                }

                // Avoid user's own /16 subnet on hop 0 when alternatives exist
                if n_u > relay_hops {
                    let u_sub = peer_subnets[user_peer_indices[q_i] as usize];
                    if let Ok(u_pos) = u_subs.binary_search(&u_sub) {
                        if chosen_subs[0] == u_pos {
                            chosen_subs[0] = (chosen_subs[0] + 1) % n_u;
                            if relay_hops >= 2 && chosen_subs[1] == chosen_subs[0] {
                                chosen_subs[1] = (chosen_subs[1] + 1) % n_u;
                            }
                        }
                    }
                }

                for h in 0..relay_hops {
                    let s_i = chosen_subs[h];
                    let st = starts[s_i];
                    let len = ends[s_i] - st;
                    let off = (rand_f64(&mut rng_state) * (len as f64)).floor() as usize;
                    let idx_in_group = st + off.min(len.saturating_sub(1));
                    hop_peers[q_i * relay_hops + h] = sorted_idx[idx_in_group];
                }
            }
        } else {
            let n_on = online_peer_indices.len();
            for q_i in 0..q_n {
                for h in 0..relay_hops {
                    let pick = rand_bounded(&mut rng_state, n_on);
                    hop_peers[q_i * relay_hops + h] = online_peer_indices[pick];
                }
            }
        }
    }

    for q_i in 0..q_n {
        let src_base = q_i * k_real;
        let dst_base = q_i * n_fetch;
        fetch_cells[dst_base..dst_base + k_real]
            .copy_from_slice(&query_target_cells[src_base..src_base + k_real]);
        is_real[dst_base..dst_base + k_real].fill(1);
        for d in 0..decoy_cells {
            fetch_cells[dst_base + k_real + d] = rand_bounded(&mut rng_state, num_cells.max(1)) as i64;
            is_real[dst_base + k_real + d] = 0;
        }
    }

    (hop_peers, fetch_cells, is_real)
}

/// Exact fixed `2,048`-byte encrypted onion wire frame (`MNET` v1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OnionFrame(pub [u8; ONION_FRAME_LEN]);

impl OnionFrame {
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != ONION_FRAME_LEN {
            return Err(format!(
                "MNET wire frame must be exactly {ONION_FRAME_LEN} bytes, got {}",
                bytes.len()
            ));
        }
        let mut arr = [0u8; ONION_FRAME_LEN];
        arr.copy_from_slice(bytes);
        if &arr[0..4] != ONION_MAGIC {
            return Err("Invalid MNET magic".into());
        }
        if arr[4] != ONION_VERSION {
            return Err(format!("Unsupported MNET version {}", arr[4]));
        }
        Ok(Self(arr))
    }

    pub fn frame_kind(&self) -> u8 {
        self.0[5]
    }

    pub fn circuit_id(&self) -> u64 {
        u64::from_le_bytes(self.0[8..16].try_into().unwrap())
    }

    pub fn nonce(&self) -> [u8; 16] {
        self.0[16..32].try_into().unwrap()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PeeledLayer {
    Forward {
        next_hop: String,
        next_frame: OnionFrame,
    },
    Deliver {
        payload: Vec<u8>,
    },
}

fn xor_keystream(out: &mut [u8], key: &[u8; 32], nonce: &[u8; 16], domain: u8) {
    let mut counter: u32 = 0;
    let mut off = 0usize;
    let mut blk_in = [0u8; 54];
    blk_in[0..32].copy_from_slice(key);
    blk_in[32..48].copy_from_slice(nonce);
    blk_in[48] = domain;
    while off < out.len() {
        blk_in[49..53].copy_from_slice(&counter.to_le_bytes());
        blk_in[53] = 0xA7;
        let stream = blake2b(&blk_in, 64);
        let take = (out.len() - off).min(64);
        for i in 0..take {
            out[off + i] ^= stream[i];
        }
        off += take;
        counter += 1;
    }
}

fn compute_frame_mac(key: &[u8; 32], header_prefix: &[u8; 32], body: &[u8; ONION_BODY_LEN]) -> [u8; 16] {
    let mut input = Vec::with_capacity(32 + 4 + 32 + ONION_BODY_LEN);
    input.extend_from_slice(key);
    input.extend_from_slice(b"MAC1");
    input.extend_from_slice(header_prefix);
    input.extend_from_slice(body);
    let d = blake2b(&input, 16);
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&d);
    tag
}

#[inline]
fn ct_eq16(a: &[u8], b: &[u8]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn derive_nonce(seed: u64, tag: u64) -> [u8; 16] {
    let mut inp = [0u8; 16];
    inp[0..8].copy_from_slice(&seed.to_le_bytes());
    inp[8..16].copy_from_slice(&tag.to_le_bytes());
    let d = blake2b(&inp, 16);
    let mut out = [0u8; 16];
    out.copy_from_slice(&d);
    out
}

/// Construct a fixed-`2,048 B` multi-hop Sphinx-style onion query frame.
/// Every relay layer (`0..hops.len()`) shifts left by `100 B` upon peeling and generates
/// deterministic padding matching the inner layer's precomputed MAC cleanly.
pub fn wrap_onion_query(
    circuit_id: u64,
    hops: &[(&str, [u8; 32])],
    host_key: &[u8; 32],
    payload: &[u8],
    seed: u64,
) -> Result<OnionFrame, String> {
    let h = hops.len();
    let max_payload = ONION_BODY_LEN.saturating_sub(3 + h * RELAY_STEP_OVERHEAD);
    if payload.len() > max_payload {
        return Err(format!(
            "Onion payload too large ({} B > {} B max for {h} hops)",
            payload.len(),
            max_payload
        ));
    }
    for &(addr, _) in hops {
        let alen = addr.len();
        if alen == 0 || alen > RELAY_STEP_OVERHEAD - 35 {
            return Err(format!("Invalid relay address length: {alen}"));
        }
    }

    let mut hop_nonces = Vec::with_capacity(h + 1);
    for idx in 0..=h {
        hop_nonces.push(derive_nonce(seed, ((circuit_id << 8) ^ (idx as u64)).wrapping_add(1)));
    }
    let host_nonce = hop_nonces[h];

    // 1. Precompute 2,100-byte relay keystreams and the forward Sphinx filler `phi`
    let mut relay_streams = Vec::with_capacity(h);
    let mut phi: Vec<u8> = Vec::with_capacity(h * RELAY_STEP_OVERHEAD);
    for (idx, &(_, key)) in hops.iter().enumerate() {
        let mut s = vec![0u8; ONION_BODY_LEN + RELAY_STEP_OVERHEAD];
        xor_keystream(&mut s, &key, &hop_nonces[idx], 0x11);
        phi.extend(std::iter::repeat(0u8).take(RELAY_STEP_OVERHEAD));
        let s_start = ONION_BODY_LEN - idx * RELAY_STEP_OVERHEAD;
        for i in 0..phi.len() {
            phi[i] ^= s[s_start + i];
        }
        relay_streams.push(s);
    }

    // 2. Construct innermost encrypted body + MAC for CellHost
    let mut body = [0u8; ONION_BODY_LEN];
    let usable = ONION_BODY_LEN - h * RELAY_STEP_OVERHEAD;
    body[0] = STEP_TAG_DELIVER;
    body[1..3].copy_from_slice(&(payload.len() as u16).to_le_bytes());
    body[3..3 + payload.len()].copy_from_slice(payload);
    let mut host_stream = vec![0u8; usable];
    xor_keystream(&mut host_stream, host_key, &host_nonce, 0x11);
    for i in 0..usable {
        body[i] ^= host_stream[i];
    }
    if h > 0 {
        body[usable..ONION_BODY_LEN].copy_from_slice(&phi);
    }

    let mut next_header_prefix = [0u8; 32];
    next_header_prefix[0..4].copy_from_slice(ONION_MAGIC);
    next_header_prefix[4] = ONION_VERSION;
    next_header_prefix[5] = FRAME_KIND_FORWARD;
    next_header_prefix[8..16].copy_from_slice(&circuit_id.to_le_bytes());
    next_header_prefix[16..32].copy_from_slice(&host_nonce);
    let mut next_mac = compute_frame_mac(host_key, &next_header_prefix, &body);

    // 3. Wrap outward through each relay hop in reverse order
    for idx in (0..h).rev() {
        let (addr, key) = hops[idx];
        let mut routing = [0u8; RELAY_STEP_OVERHEAD];
        routing[0] = STEP_TAG_FORWARD;
        let abytes = addr.as_bytes();
        routing[1..3].copy_from_slice(&(abytes.len() as u16).to_le_bytes());
        routing[3..3 + abytes.len()].copy_from_slice(abytes);
        routing[RELAY_STEP_OVERHEAD - 32..RELAY_STEP_OVERHEAD - 16]
            .copy_from_slice(&next_header_prefix[16..32]);
        routing[RELAY_STEP_OVERHEAD - 16..RELAY_STEP_OVERHEAD].copy_from_slice(&next_mac);

        let mut next_body = [0u8; ONION_BODY_LEN];
        next_body[0..RELAY_STEP_OVERHEAD].copy_from_slice(&routing);
        next_body[RELAY_STEP_OVERHEAD..ONION_BODY_LEN]
            .copy_from_slice(&body[0..ONION_BODY_LEN - RELAY_STEP_OVERHEAD]);

        let stream = &relay_streams[idx];
        for i in 0..ONION_BODY_LEN {
            next_body[i] ^= stream[i];
        }
        body = next_body;

        next_header_prefix[16..32].copy_from_slice(&hop_nonces[idx]);
        next_mac = compute_frame_mac(&key, &next_header_prefix, &body);
    }

    let mut wire = [0u8; ONION_FRAME_LEN];
    wire[0..32].copy_from_slice(&next_header_prefix);
    wire[32..48].copy_from_slice(&next_mac);
    wire[48..ONION_FRAME_LEN].copy_from_slice(&body);
    Ok(OnionFrame(wire))
}

/// Verify `MAC` in constant time and peel one forward onion layer.
pub fn peel_onion_layer(frame: &OnionFrame, my_key: &[u8; 32]) -> Result<PeeledLayer, String> {
    if frame.0[5] != FRAME_KIND_FORWARD {
        return Err("Expected FORWARD onion frame".into());
    }
    let header_prefix: [u8; 32] = frame.0[0..32].try_into().unwrap();
    let body: [u8; ONION_BODY_LEN] = frame.0[48..ONION_FRAME_LEN].try_into().unwrap();
    let expected_mac = compute_frame_mac(my_key, &header_prefix, &body);
    if !ct_eq16(&expected_mac, &frame.0[32..48]) {
        return Err("Onion frame MAC verification failed".into());
    }

    let nonce = frame.nonce();
    let mut ext = [0u8; ONION_BODY_LEN + RELAY_STEP_OVERHEAD];
    ext[0..ONION_BODY_LEN].copy_from_slice(&body);
    xor_keystream(&mut ext, my_key, &nonce, 0x11);

    match ext[0] {
        STEP_TAG_FORWARD => {
            let addr_len = u16::from_le_bytes([ext[1], ext[2]]) as usize;
            if addr_len == 0 || addr_len > RELAY_STEP_OVERHEAD - 35 {
                return Err("Corrupt next-hop address length".into());
            }
            let next_hop = std::str::from_utf8(&ext[3..3 + addr_len])
                .map_err(|_| "Invalid UTF-8 next-hop address".to_string())?
                .to_string();
            let inner_nonce = &ext[RELAY_STEP_OVERHEAD - 32..RELAY_STEP_OVERHEAD - 16];
            let inner_mac = &ext[RELAY_STEP_OVERHEAD - 16..RELAY_STEP_OVERHEAD];

            let mut next_wire = [0u8; ONION_FRAME_LEN];
            next_wire[0..16].copy_from_slice(&header_prefix[0..16]);
            next_wire[16..32].copy_from_slice(inner_nonce);
            next_wire[32..48].copy_from_slice(inner_mac);
            next_wire[48..ONION_FRAME_LEN]
                .copy_from_slice(&ext[RELAY_STEP_OVERHEAD..RELAY_STEP_OVERHEAD + ONION_BODY_LEN]);

            Ok(PeeledLayer::Forward {
                next_hop,
                next_frame: OnionFrame(next_wire),
            })
        }
        STEP_TAG_DELIVER => {
            let plen = u16::from_le_bytes([ext[1], ext[2]]) as usize;
            if 3 + plen > ONION_BODY_LEN {
                return Err("Corrupt terminal payload length".into());
            }
            Ok(PeeledLayer::Deliver {
                payload: ext[3..3 + plen].to_vec(),
            })
        }
        other => Err(format!("Unknown onion step tag: {other:#x}")),
    }
}

/// Derive the deterministic reply nonce associated with a forward layer's nonce and node key.
pub fn derive_reply_nonce(node_key: &[u8; 32], forward_nonce: &[u8; 16]) -> [u8; 16] {
    let mut inp = [0u8; 52];
    inp[0..32].copy_from_slice(node_key);
    inp[32..36].copy_from_slice(b"RNON");
    inp[36..52].copy_from_slice(forward_nonce);
    let d = blake2b(&inp, 16);
    let mut out = [0u8; 16];
    out.copy_from_slice(&d);
    out
}

/// Forward nonces ordered `[hop_0, hop_1, ..., host]` for a query circuit, matching `wrap_onion_query`.
pub fn forward_nonces_for_circuit(circuit_id: u64, num_hops: usize, seed: u64) -> Vec<[u8; 16]> {
    (0..=num_hops)
        .map(|idx| derive_nonce(seed, ((circuit_id << 8) ^ (idx as u64)).wrapping_add(1)))
        .collect()
}

fn compute_inner_reply_mac(
    host_key: &[u8; 32],
    circuit_id: u64,
    host_reply_nonce: &[u8; 16],
    body_prefix: &[u8; ONION_BODY_LEN - 16],
) -> [u8; 16] {
    let mut inp = Vec::with_capacity(32 + 4 + 8 + 16 + ONION_BODY_LEN - 16);
    inp.extend_from_slice(host_key);
    inp.extend_from_slice(b"RMAC");
    inp.extend_from_slice(&circuit_id.to_le_bytes());
    inp.extend_from_slice(host_reply_nonce);
    inp.extend_from_slice(body_prefix);
    let d = blake2b(&inp, 16);
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&d);
    tag
}

/// Build CellHost fixed-2,048 B encrypted reply packet (in-place full-body MAC + CTR encryption).
pub fn build_host_reply(
    circuit_id: u64,
    host_key: &[u8; 32],
    reply_payload: &[u8],
    forward_host_nonce: &[u8; 16],
) -> Result<OnionFrame, String> {
    if reply_payload.len() > ONION_BODY_LEN - 18 {
        return Err("Reply payload exceeds MNET body capacity".into());
    }
    let reply_nonce = derive_reply_nonce(host_key, forward_host_nonce);
    let mut body = [0u8; ONION_BODY_LEN];
    body[0..2].copy_from_slice(&(reply_payload.len() as u16).to_le_bytes());
    body[2..2 + reply_payload.len()].copy_from_slice(reply_payload);

    let prefix: &[u8; ONION_BODY_LEN - 16] = body[0..ONION_BODY_LEN - 16].try_into().unwrap();
    let inner_mac = compute_inner_reply_mac(host_key, circuit_id, &reply_nonce, prefix);
    body[ONION_BODY_LEN - 16..ONION_BODY_LEN].copy_from_slice(&inner_mac);

    xor_keystream(&mut body, host_key, &reply_nonce, 0x22);

    let mut hdr = [0u8; 32];
    hdr[0..4].copy_from_slice(ONION_MAGIC);
    hdr[4] = ONION_VERSION;
    hdr[5] = FRAME_KIND_REPLY;
    hdr[8..16].copy_from_slice(&circuit_id.to_le_bytes());
    hdr[16..32].copy_from_slice(&reply_nonce);
    let outer_mac = compute_frame_mac(host_key, &hdr, &body);

    let mut wire = [0u8; ONION_FRAME_LEN];
    wire[0..32].copy_from_slice(&hdr);
    wire[32..48].copy_from_slice(&outer_mac);
    wire[48..ONION_FRAME_LEN].copy_from_slice(&body);
    Ok(OnionFrame(wire))
}

/// Wrap an inward reply packet in place along an open relay circuit (constant `2,048 B`).
pub fn wrap_relay_reply(
    inner: &OnionFrame,
    relay_key: &[u8; 32],
    forward_relay_nonce: &[u8; 16],
) -> Result<OnionFrame, String> {
    if inner.frame_kind() != FRAME_KIND_REPLY {
        return Err("Expected REPLY frame".into());
    }
    let reply_nonce = derive_reply_nonce(relay_key, forward_relay_nonce);
    let mut body: [u8; ONION_BODY_LEN] = inner.0[48..ONION_FRAME_LEN].try_into().unwrap();
    xor_keystream(&mut body, relay_key, &reply_nonce, 0x22);

    let mut hdr = [0u8; 32];
    hdr[0..16].copy_from_slice(&inner.0[0..16]);
    hdr[16..32].copy_from_slice(&reply_nonce);
    let outer_mac = compute_frame_mac(relay_key, &hdr, &body);

    let mut wire = [0u8; ONION_FRAME_LEN];
    wire[0..32].copy_from_slice(&hdr);
    wire[32..48].copy_from_slice(&outer_mac);
    wire[48..ONION_FRAME_LEN].copy_from_slice(&body);
    Ok(OnionFrame(wire))
}

/// Client unwraps encrypted reverse reply back through relays -> CellHost, verifying wire & inner MACs.
pub fn unwrap_client_reply(
    outer: &OnionFrame,
    circuit_id: u64,
    hops_keys_in_order: &[[u8; 32]],
    host_key: &[u8; 32],
    seed: u64,
) -> Result<Vec<u8>, String> {
    if outer.frame_kind() != FRAME_KIND_REPLY {
        return Err("Expected REPLY frame".into());
    }
    let fwd_nonces = forward_nonces_for_circuit(circuit_id, hops_keys_in_order.len(), seed);

    let mut body: [u8; ONION_BODY_LEN] = outer.0[48..ONION_FRAME_LEN].try_into().unwrap();
    if let Some(first_key) = hops_keys_in_order.first() {
        let hdr: [u8; 32] = outer.0[0..32].try_into().unwrap();
        let expected_outer = compute_frame_mac(first_key, &hdr, &body);
        if !ct_eq16(&expected_outer, &outer.0[32..48]) {
            return Err("Entry relay reply MAC verification failed".into());
        }
    } else {
        let hdr: [u8; 32] = outer.0[0..32].try_into().unwrap();
        let expected_outer = compute_frame_mac(host_key, &hdr, &body);
        if !ct_eq16(&expected_outer, &outer.0[32..48]) {
            return Err("Host reply MAC verification failed".into());
        }
    }

    for (idx, relay_key) in hops_keys_in_order.iter().enumerate() {
        let rnonce = derive_reply_nonce(relay_key, &fwd_nonces[idx]);
        xor_keystream(&mut body, relay_key, &rnonce, 0x22);
    }

    let host_rnonce = derive_reply_nonce(host_key, &fwd_nonces[hops_keys_in_order.len()]);
    xor_keystream(&mut body, host_key, &host_rnonce, 0x22);

    let prefix: &[u8; ONION_BODY_LEN - 16] = body[0..ONION_BODY_LEN - 16].try_into().unwrap();
    let expected_inner = compute_inner_reply_mac(host_key, circuit_id, &host_rnonce, prefix);
    if !ct_eq16(&expected_inner, &body[ONION_BODY_LEN - 16..ONION_BODY_LEN]) {
        return Err("Inner host reply MAC verification failed".into());
    }

    let plen = u16::from_le_bytes([body[0], body[1]]) as usize;
    if 2 + plen > ONION_BODY_LEN - 16 {
        return Err("Corrupt reply length".into());
    }
    Ok(body[2..2 + plen].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_planner_enforces_distinct_subnets_and_avoids_user_subnet() {
        let n_peers = 200usize;
        let online: Vec<i64> = (0..n_peers as i64).collect();
        let subnets: Vec<u64> = (0..n_peers as u64).map(|i| 500 + (i / 4)).collect(); // 50 subnets
        let users: Vec<i64> = (0..64i64).collect();
        let targets: Vec<i64> = (0..64 * 3).map(|i| (i % 256) as i64).collect();

        let (hops, fetch, is_real) =
            plan_oblivious_routes_batch(&online, &subnets, 256, &users, &targets, 3, 2, true, 1, 99);
        assert_eq!(hops.len(), 64 * 2);
        assert_eq!(fetch.len(), 64 * 4);
        assert_eq!(is_real.len(), 64 * 4);

        for q in 0..64 {
            let r0 = hops[q * 2] as usize;
            let r1 = hops[q * 2 + 1] as usize;
            let u = users[q] as usize;
            assert_ne!(subnets[r0], subnets[r1]);
            assert_ne!(subnets[r0], subnets[u]);
            assert_eq!(&is_real[q * 4..q * 4 + 4], &[1, 1, 1, 0]);
        }
    }

    #[test]
    fn sphinx_2048_two_hop_onion_roundtrip_and_mac_tamper_rejected() {
        let k1 = [0x11u8; 32];
        let k2 = [0x22u8; 32];
        let kh = [0x33u8; 32];
        let payload: Vec<u8> = (0..1100).map(|i| (i * 17 % 251) as u8).collect();

        let f0 = wrap_onion_query(
            777,
            &[("127.0.0.1:4102", k1), ("127.0.0.1:4103", k2)],
            &kh,
            &payload,
            12345,
        )
        .unwrap();
        assert_eq!(f0.as_bytes().len(), 2048);

        // Wrong key must fail MAC
        assert!(peel_onion_layer(&f0, &k2).is_err());

        // Single-bit tamper must fail MAC
        let mut tampered = f0.clone();
        tampered.0[600] ^= 0x01;
        assert!(peel_onion_layer(&tampered, &k1).is_err());

        // Valid 2-hop peel
        let f1 = match peel_onion_layer(&f0, &k1).unwrap() {
            PeeledLayer::Forward {
                next_hop,
                next_frame,
            } => {
                assert_eq!(next_hop, "127.0.0.1:4102");
                assert_eq!(next_frame.as_bytes().len(), 2048);
                next_frame
            }
            _ => panic!("expected Forward at hop 1"),
        };

        let f2 = match peel_onion_layer(&f1, &k2).unwrap() {
            PeeledLayer::Forward {
                next_hop,
                next_frame,
            } => {
                assert_eq!(next_hop, "127.0.0.1:4103");
                assert_eq!(next_frame.as_bytes().len(), 2048);
                next_frame
            }
            _ => panic!("expected Forward at hop 2"),
        };

        match peel_onion_layer(&f2, &kh).unwrap() {
            PeeledLayer::Deliver { payload: dec } => assert_eq!(dec, payload),
            _ => panic!("expected Deliver at host"),
        }

        // Reverse 2-hop encrypted reply round-trip
        let reply = b"top-20-doc-ids-payload".to_vec();
        let fwd_nonces = forward_nonces_for_circuit(777, 2, 12345);
        let r_host = build_host_reply(777, &kh, &reply, &fwd_nonces[2]).unwrap();
        let r2 = wrap_relay_reply(&r_host, &k2, &fwd_nonces[1]).unwrap();
        let r1 = wrap_relay_reply(&r2, &k1, &fwd_nonces[0]).unwrap();
        assert_eq!(r1.as_bytes().len(), 2048);
        let recovered = unwrap_client_reply(&r1, 777, &[k1, k2], &kh, 12345).unwrap();
        assert_eq!(recovered, reply);
    }
}
