# RFC-002: `meridian-net` P2P Protocol, Framing & C-ABI Contract

- **Status:** Frozen for Phase B (`crates/meridian-net`)
- **Reference Prototype:** `oracle2/protocol.py`
- **Oracle Gates:** Stage-0 `Oracle #2` (`10` P2P/Sybil defense gates + `6` hard resource budget caps across `10,000` honest + `1,000` malicious peers + `RT2-001..004`)

## 1. Subnet-First HRW & Crawl Quorum Contract

- **Canonical SplitMix64 Mixing (`hrw_hash_u64(a, b, salt)`):**
  - `x = a.wrapping_mul(0x9E3779B97F4A7C15)`
  - `y = b.wrapping_mul(0xBF58476D1CE4E5B9)`
  - `z = x ^ y ^ salt`
  - `z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9)`
  - `z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB)`
  - Return `z ^ (z >> 31)`
- **Domain Separation Salts & Defaults:**
  - Semantic Cell replica placement (`r_replicas = 11`, `pow_bits >= 18`, `subnet_first_hrw = true`): `salt_outer = 0x0A11_CE01`, `salt_inner = 0x0BEE_F001`.
  - Rendezvous crawl leases (`crawl_quorum_k = 3`, `pow_bits >= 18`, `subnet_first_hrw = true`): `salt_outer = 0x0C4A_0101`, `salt_inner = 0x0D03_A101`.
- **Two-Level Election:** When `subnet_first_hrw` is enabled, unique `/16` `subnet_prefix` values are ranked first via `hrw_hash_u64(subnet, bucket, salt_outer)` and at most one winning eligible peer (`pow_bits >= min_pow_bits`) is elected inside each top-`k` `/16` subnet via `hrw_hash_u64(peer_id, bucket, salt_inner)`.
- **2-of-3 Distinct-Subnet Crawl Quorum:** `admit_crawl_update` accepts a `content_digest` strictly when at least `crawl_quorum_threshold` (`2`) distinct `/16` subnets represented by current Rendezvous lease holders submit identical `content_digest` proposals (counting at most one vote per `/16` subnet).

## 2. GossipSub Hot-Delta Ring Buffer (`MND1` v1)

All multi-byte integers and IEEE-754 floats are **little-endian**.

| Offset / Size | Field | Encoding | Notes |
| :--- | :--- | :--- | :--- |
| `0..4` (`4 B`) | `magic` | `b"MND1"` | Hot-delta frame magic |
| `4..5` (`1 B`) | `version` | `u8` (`1`) | Frame version |
| `5..13` (`8 B`) | `submission_id` | `u64` | Unique submission identifier |
| `13..21` (`8 B`) | `domain_id` | `u64` | Target domain identifier |
| `21..29` (`8 B`) | `peer_id` | `u64` | Submitting publisher/relay peer |
| `29..37` (`8 B`) | `subnet_prefix` | `u64` | Origin `/16` prefix |
| `37..41` (`4 B`) | `epoch` | `u32` | Epoch sequence number |
| `41..49` (`8 B`) | `pow_seconds` | `f64` | Attached Hashcash work equivalent |
| `49..53` (`4 B`) | `payload_len` | `u32` | Compressed delta payload length |
| `53..` | `payload` | `u8[payload_len]` | Signed/compressed delta record bytes |

- **Progressive Per-Domain Hashcash:** For a domain's `k`-th admitted delta inside an epoch (`0 <= k <= 16` exponent clamp), required work is `base_publish_pow_s * progressive_pow_exponent^k` (default `2.0 * 2^k` seconds).
- **Out-of-Order Admission & `/16` Fair-Share Quotas:** Submissions are ordered ascending by `(pow_seconds, submission_id)` before evaluating progressive per-domain thresholds (`max_capsules_per_domain_per_epoch = 4`) so out-of-order GossipSub arrivals never falsely drop honest early updates. Qualified candidates are broken into fair-share order using little-endian 64-bit `BLAKE2b(str(submission_id))` tie-breakers and capped at `max_capsules_per_subnet_per_epoch = 8` before truncating to ring-buffer `capacity`.

## 3. Oblivious 2-Hop Onion Wire Frame (`MNET` v1)

Every forwarded query and reverse reply frame on the wire has an **exact constant length of `2,048` bytes** (`48 B` header + `2,000 B` encrypted body), carrying no cleartext hop counter or payload length.

| Offset / Size | Field | Encoding | Notes |
| :--- | :--- | :--- | :--- |
| `0..4` (`4 B`) | `magic` | `b"MNET"` | Onion frame magic |
| `4..5` (`1 B`) | `version` | `u8` (`1`) | Protocol version |
| `5..6` (`1 B`) | `frame_kind` | `u8` | `1 = FORWARD`, `2 = REPLY` |
| `6..8` (`2 B`) | `reserved` | `[u8; 2]` | Zeroed reserved bytes |
| `8..16` (`8 B`) | `circuit_id` | `u64` | Ephemeral single-query circuit ID |
| `16..32` (`16 B`) | `nonce` | `[u8; 16]` | Per-hop 128-bit frame nonce |
| `32..48` (`16 B`) | `mac` | `[u8; 16]` | Encrypt-then-MAC `BLAKE2b-128` tag over header prefix + encrypted `body` |
| `48..2048` (`2000 B`) | `body` | `[u8; 2000]` | Encrypted onion layer |

- **Cleartext Plaintext Step Format (inside `body` encryption):**
  - Relay step (`tag = 0x01`): `tag (1 B) | addr_len (u16 LE) | next_hop_utf8 | payload_prefix[2000 - RELAY_STEP_OVERHEAD]`
  - Terminal Cell-Host step (`tag = 0x02`): `tag (1 B) | payload_len (u16 LE) | query_payload | zero/deterministic tail`
- **Constant-Length Layer Peeling:** Each relay peels its `2,000 B` body with a BLAKE2b-CTR keystream derived from `(relay_key, nonce)` after constant-time MAC verification, shifts out the `100 B` (`RELAY_STEP_OVERHEAD`) hop routing prefix, appends `100 B` of deterministic public tail padding derived from the inner nonce so the outer Encrypt-then-MAC tag constructed by the client verifies cleanly at the next hop, and sleeps `mix_jitter_ms` (`<= 18 ms` simulated mix budget) with `1` decoy cell query.
- **Transport Cryptographic Boundary:** Phase B uses zero-dependency RFC 7693 BLAKE2b-CTR + Encrypt-then-MAC as the deterministic symmetric cipher primitive behind a self-contained trait/module boundary so QUIC TLS 1.3 + X25519 ephemeral key exchange drops in directly for internet deployment.

## 4. Local Personalized PageRank & Bandwidth Reciprocity

- **Local PPR Trust Lens:** `ppr_alpha = 0.65`, `ppr_iters = 25`, dangling-node probability mass recycled strictly into user-specified `seed_domains`.
- **Reciprocity + Bounded Mobile Free Tier:** `80%` capacity reserved for credit-weighted reciprocity (`peer_id` demand weighted by `demand_units * max(reciprocity_credit, 1e-6)`), `20%` (`free_tier_capacity_frac = 0.20`) shared equitably across zero-credit clients capped at `1.0` unit per peer and `2.5` units per `/16` subnet, enforcing strict capacity conservation.

## 5. C-ABI Foreign Function Interface (`libmeridian_net.so`)

All exported symbols catch panics across FFI boundaries and return non-zero status codes on invalid inputs (`0 = OK`, `-1 = error`):

- `meridian_net_hrw_select_k(...) -> i32`
- `meridian_net_compute_trust_lens(...) -> i32`
- `meridian_net_admit_crawl_update(...) -> i32`
- `meridian_net_required_publish_pow_seconds(base_pow_s, exponent, domain_update_index) -> f64`
- `meridian_net_admit_delta_capsules(...) -> i32`
- `meridian_net_plan_oblivious_routes_batch(...) -> i32`
- `meridian_net_allocate_bandwidth(...) -> i32`
