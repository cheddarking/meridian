# RFC-003: `meridian-crawl` Protocol, Wire Formats & C-ABI Contract

- **Status:** Frozen for Phase B (`crates/meridian-crawl`)
- **Reference Prototypes:** `oracle3/machines.py`, `oracle3/specs/{CrawlLease,Attestation,LsmCompaction,Vec2VecBridge}.tla`
- **Oracle Gates:** Stage-0 `Oracle #3` (`67,035` exhaustive BFS states / `343,987` transitions across all 4 formal protocol state machines, scaled chaos fuzzers, `256-d` Orthogonal Procrustes alignment `>= 0.96` cosine, and 1-to-1 `TLA+` spec invariant parity)

## 1. `/.well-known/webindex` Signed Site Capsule (`MWI1` v1)

All multi-byte integers are **little-endian**.

| Offset / Size | Field | Encoding | Notes |
| :--- | :--- | :--- | :--- |
| `0..4` (`4 B`) | `magic` | `b"MWI1"` | Signed Site Capsule magic |
| `4..5` (`1 B`) | `version` | `u8` (`1`) | Format version |
| `5..13` (`8 B`) | `epoch` | `u64` | Monotonic origin update epoch |
| `13..21` (`8 B`) | `timestamp_unix` | `u64` | Unix timestamp (seconds) |
| `21..29` (`8 B`) | `pow_nonce` | `u64` | Hashcash micro-PoW counter |
| `29..30` (`1 B`) | `pow_bits` | `u8` | Claimed leading-zero difficulty bits |
| `30..62` (`32 B`) | `publisher_key_id` | `[u8; 32]` | Domain/TLS publisher key identifier |
| `62..94` (`32 B`) | `content_digest` | `[u8; 32]` | Canonical document digest |
| `94..126` (`32 B`) | `signature` | `[u8; 32]` | Publisher signature tag |
| `126..128` (`2 B`) | `domain_len` | `u16` | Byte length of domain UTF-8 |
| `domain_len B` | `domain` | UTF-8 | Normalized origin domain |
| `2 B` | `url_len` | `u16` | Byte length of canonical URL UTF-8 |
| `url_len B` | `canonical_url` | UTF-8 | Canonical origin URL |
| `2 B` | `chunk_count` | `u16` | Number of passage chunks |
| `chunk_count * (4 B + len)` | `passage_chunks` | `(u32, UTF-8)[]` | Clean semantic passage chunks |

- **Canonical Content Digest (`content_digest`):** `BLAKE2b-256(b"MWI1-DOC" || domain_len_le || domain || url_len_le || url || chunk_count_le || repeat(chunk_len_le || chunk))`.
- **Hashcash Micro-PoW:** `leading_zero_bits(BLAKE2b-256(b"MWI1-POW" || domain_len_le || domain || content_digest || epoch_le || pow_nonce_le)) >= pow_bits`.
- **Cryptographic Signing Boundary:** Phase B uses constant-time keyed domain-separated `BLAKE2b-256(b"MWI1-SIG" || publisher_secret || content_digest || epoch_le || timestamp_le || pow_nonce_le || pow_bits || publisher_key_id)` with zero external dependencies, isolated behind `sign_capsule`/`verify_signature` so Ed25519 drops in directly for public internet deployment.

## 2. `robots.txt` & `noindex` Compliance

- Group resolution matches `User-agent: MeridianBot` specifically before falling back to `User-agent: *`, stripping `#` comments.
- Longest matching path prefix wins between `Allow:` and `Disallow:` rules (ties resolve in favor of `Allow`).
- `Crawl-delay` directives throttle origin fetches to `delay_rem == 0` ticks.
- HTML `<meta name="robots"|"meridianbot" content="...noindex...">` and HTTP `X-Robots-Tag: noindex` directives block crawl commits (`NoIndexRespect`).

## 3. Skew-Fenced `k=3` Rendezvous Crawl Leases (`CrawlLease.tla`)

- Candidate holders for any domain are elected deterministically via `meridian_net::hrw::select_crawl_lease_holders` (`k = 3`, `pow_bits >= 18`, `subnet_first_hrw = true`).
- Active lease budget tracks `active_reserved = count(coord_rem >= 0 || fence_rem > 0) <= k_leases`.
- Both early coordinator revocation (`ReclaimLease`) and **natural clock expiry (`coord_rem[p] == 0` -> `AdvanceTick`)** preserve a `skew_grace_multiplier * max_skew` cooldown fence (`2 * max_skew`) before reallocating that slot (`BoundedLeaseHolders`, `MonotonicFencing`, `ZeroDDoSOriginBound`).

## 4. 2-of-3 Quorum & zkTLS Attestation (`Attestation.tla`)

- Commits enforce strict monotonic epochs (`epoch > committed_epoch`).
- Any signer submitting conflicting digests inside the same epoch is permanently banned (`banned_signers`), and valid quorums count distinct non-banned signers across unique `/16` subnets (`>= quorum_threshold = 2`).
- Constant-time `ZkTlsProof` commitments bind `(domain_id, epoch, content_digest, notary_id)` under `BLAKE2b-128`, blocking forged proofs and stale-epoch replays.

## 5. Double-Buffered Atomic LSM Compaction (`LsmCompaction.tla`)

- Write path buffers incoming puts/tombstones durably into `active.wal` without stalling behind background merges.
- Compaction freezes `active -> frozen.wal` (`Idle -> Frozen`), builds merged `staging.snap` (`Frozen -> Staged`) clearing deleted payload bytes while retaining tombstone `seq` tags (`NoZombieResurrection`), and commits `base` + `BLAKE2b-256` `committed_merkle` via `fsync(manifest.tmp) + atomic rename -> manifest.bin` (`Staged -> Idle`).
- Linearizable `get()` selects the maximum `seq` across `active`, `frozen`, and `base`. Crash recovery drops volatile `staging` and reloads durable `manifest.bin`, `frozen.wal`, and `active.wal` with zero lost writes.

## 6. Rolling 1-Epoch `Vec2Vec` Procrustes Bridge (`Vec2VecBridge.tla`)

- Epoch rollouts enforce `max_epoch - min_epoch <= 1` (`BoundedEpochWindow`), keeping the prior epoch operational until the alignment bridge clears `one_hop_mean_cosine >= 0.96` across held-out queries (`ZeroFlagDayBlindness`, `VerifiedBridgeRequired`).
- Old epochs retire strictly after `100%` of Semantic Cells migrate (`NoPrematureBridgeDrop`).
- Pure-Rust solver computes `M = A_src^T * A_tgt` across CPU cores and runs Newton–Schulz polar orthogonalization `X_{k+1} = 0.5 * X_k * (3I - X_k^T X_k)` to `max |X^T X - I| < 1e-7`.

## 7. C-ABI Foreign Function Interface (`libmeridian_crawl.so`)

All exported symbols catch panics across FFI boundaries and return `0` on success or non-zero error codes on invalid arguments:

- `meridian_crawl_bfs_verify_all(out_states, out_transitions, out_passed, out_elapsed_ms) -> i32`
- `meridian_crawl_fuzz_lsm(trials, ops_per_trial, num_keys, seed, out_steps, out_failures) -> i32`
- `meridian_crawl_fuzz_leases(trials, ticks_per_trial, num_peers, k_leases, lease_ttl, crawl_delay, max_skew, seed, out_steps, out_failures) -> i32`
- `meridian_crawl_fuzz_attestation(trials, steps_per_trial, seed, out_steps, out_failures) -> i32`
- `meridian_crawl_fit_procrustes(anchors_src_ptr, anchors_tgt_ptr, num_anchors, dim, out_w_ptr, out_ortho_err) -> i32`
- `meridian_crawl_verify_vec2vec(dim, num_anchors, num_queries, seed, out_one_hop_cos, out_three_hop_cos, out_ortho_err, out_passed) -> i32`
- `meridian_crawl_capsule_roundtrip_check(pow_bits, out_wire_bytes, out_hashes_tried, out_valid) -> i32`
