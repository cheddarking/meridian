//! Double-Buffered Atomic LSM Delta Compaction with real disk WAL + manifest crash recovery (`LsmCompaction.tla`).

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use meridian_compress::crypto::blake2b;

const MANIFEST_MAGIC: &[u8; 4] = b"MLSM";
const MANIFEST_VERSION: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompactionPhase {
    Idle = 0,
    Frozen = 1,
    Staged = 2,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LsmEntry {
    pub value: Option<Vec<u8>>, // None marks tombstone deletion
    pub seq: u64,
}

pub fn compute_merkle_root(map: &BTreeMap<Vec<u8>, LsmEntry>) -> [u8; 32] {
    let mut buf = Vec::with_capacity(map.len() * 24 + 8);
    buf.extend_from_slice(b"MLSM-MRK");
    buf.extend_from_slice(&(map.len() as u32).to_le_bytes());
    for (k, entry) in map {
        buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
        buf.extend_from_slice(k);
        buf.extend_from_slice(&entry.seq.to_le_bytes());
        match &entry.value {
            Some(v) => {
                buf.push(1);
                buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
                buf.extend_from_slice(v);
            }
            None => {
                buf.push(0);
            }
        }
    }
    let d = blake2b(&buf, 32);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

fn merge_layer_maps(
    older: &BTreeMap<Vec<u8>, LsmEntry>,
    newer: &BTreeMap<Vec<u8>, LsmEntry>,
) -> BTreeMap<Vec<u8>, LsmEntry> {
    let mut merged = older.clone();
    for (k, entry) in newer {
        let replace = match merged.get(k) {
            Some(prev) => entry.seq > prev.seq,
            None => true,
        };
        if replace {
            merged.insert(k.clone(), entry.clone());
        }
    }
    merged
}

fn encode_wal_record(key: &[u8], entry: &LsmEntry) -> Vec<u8> {
    let vlen = entry.value.as_ref().map(|v| v.len()).unwrap_or(0);
    let mut buf = Vec::with_capacity(17 + key.len() + vlen);
    buf.push(if entry.value.is_some() { 1 } else { 2 });
    buf.extend_from_slice(&entry.seq.to_le_bytes());
    buf.extend_from_slice(&(key.len() as u32).to_le_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(&(vlen as u32).to_le_bytes());
    if let Some(v) = &entry.value {
        buf.extend_from_slice(v);
    }
    buf
}

fn read_wal_file(path: &Path) -> io::Result<BTreeMap<Vec<u8>, LsmEntry>> {
    let mut map = BTreeMap::new();
    if !path.is_file() {
        return Ok(map);
    }
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let mut pos = 0usize;
    while pos < bytes.len() {
        if pos + 17 > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Truncated WAL header",
            ));
        }
        let op = bytes[pos];
        let seq = u64::from_le_bytes(bytes[pos + 1..pos + 9].try_into().unwrap());
        let klen = u32::from_le_bytes(bytes[pos + 9..pos + 13].try_into().unwrap()) as usize;
        pos += 13;
        if pos + klen + 4 > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Truncated WAL key",
            ));
        }
        let key = bytes[pos..pos + klen].to_vec();
        pos += klen;
        let vlen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + vlen > bytes.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Truncated WAL value",
            ));
        }
        let value = match op {
            1 => Some(bytes[pos..pos + vlen].to_vec()),
            2 => None,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Unknown WAL opcode",
                ))
            }
        };
        pos += vlen;
        let replace = map.get(&key).is_none_or(|e: &LsmEntry| seq > e.seq);
        if replace {
            map.insert(key, LsmEntry { value, seq });
        }
    }
    Ok(map)
}

fn write_manifest_atomic(
    dir: &Path,
    version: u64,
    compacted_up_to_seq: u64,
    base: &BTreeMap<Vec<u8>, LsmEntry>,
) -> io::Result<[u8; 32]> {
    let merkle = compute_merkle_root(base);
    let mut out = Vec::with_capacity(base.len() * 32 + 64);
    out.extend_from_slice(MANIFEST_MAGIC);
    out.push(MANIFEST_VERSION);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&compacted_up_to_seq.to_le_bytes());
    out.extend_from_slice(&merkle);
    out.extend_from_slice(&(base.len() as u32).to_le_bytes());
    for (k, entry) in base {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k);
        out.extend_from_slice(&entry.seq.to_le_bytes());
        match &entry.value {
            Some(v) => {
                out.push(1);
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(v);
            }
            None => out.push(0),
        }
    }

    let tmp_path = dir.join("manifest.tmp");
    let final_path = dir.join("manifest.bin");
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&out)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, &final_path)?;
    Ok(merkle)
}

#[allow(clippy::type_complexity)]
fn read_manifest(
    path: &Path,
) -> io::Result<(u64, u64, [u8; 32], BTreeMap<Vec<u8>, LsmEntry>)> {
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    if bytes.len() < 57 || &bytes[0..4] != MANIFEST_MAGIC || bytes[4] != MANIFEST_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid manifest header",
        ));
    }
    let version = u64::from_le_bytes(bytes[5..13].try_into().unwrap());
    let compacted_up_to_seq = u64::from_le_bytes(bytes[13..21].try_into().unwrap());
    let merkle: [u8; 32] = bytes[21..53].try_into().unwrap();
    let count = u32::from_le_bytes(bytes[53..57].try_into().unwrap()) as usize;
    let mut pos = 57usize;
    let mut map = BTreeMap::new();
    for _ in 0..count {
        if pos + 4 > bytes.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Manifest EOF"));
        }
        let klen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if pos + klen + 9 > bytes.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Manifest EOF"));
        }
        let key = bytes[pos..pos + klen].to_vec();
        pos += klen;
        let seq = u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let has_val = bytes[pos];
        pos += 1;
        let value = if has_val == 1 {
            if pos + 4 > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Manifest EOF"));
            }
            let vlen = u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if pos + vlen > bytes.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Manifest EOF"));
            }
            let v = bytes[pos..pos + vlen].to_vec();
            pos += vlen;
            Some(v)
        } else {
            None
        };
        map.insert(key, LsmEntry { value, seq });
    }
    if compute_merkle_root(&map) != merkle {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Manifest Merkle mismatch",
        ));
    }
    Ok((version, compacted_up_to_seq, merkle, map))
}

#[derive(Debug, Clone)]
pub struct LsmDeltaStore {
    pub next_seq: u64,
    pub phase: CompactionPhase,
    pub base: BTreeMap<Vec<u8>, LsmEntry>,
    pub frozen: BTreeMap<Vec<u8>, LsmEntry>,
    pub active: BTreeMap<Vec<u8>, LsmEntry>,
    pub staging: Option<BTreeMap<Vec<u8>, LsmEntry>>,
    pub committed_merkle: [u8; 32],
    pub manifest_version: u64,
    pub compacted_up_to_seq: u64,
    storage_dir: Option<PathBuf>,
}

impl Default for LsmDeltaStore {
    fn default() -> Self {
        Self::new_in_memory()
    }
}

impl LsmDeltaStore {
    pub fn new_in_memory() -> Self {
        let base = BTreeMap::new();
        let committed_merkle = compute_merkle_root(&base);
        Self {
            next_seq: 1,
            phase: CompactionPhase::Idle,
            base,
            frozen: BTreeMap::new(),
            active: BTreeMap::new(),
            staging: None,
            committed_merkle,
            manifest_version: 0,
            compacted_up_to_seq: 0,
            storage_dir: None,
        }
    }

    /// Open or crash-recover a durable disk-backed LSM delta directory.
    pub fn open_dir(dir: &Path) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let _ = fs::remove_file(dir.join("staging.snap"));
        let _ = fs::remove_file(dir.join("manifest.tmp"));

        let manifest_path = dir.join("manifest.bin");
        let (manifest_version, compacted_up_to_seq, committed_merkle, base) =
            if manifest_path.is_file() {
                read_manifest(&manifest_path)?
            } else {
                let empty = BTreeMap::new();
                let mk = write_manifest_atomic(dir, 0, 0, &empty)?;
                (0, 0, mk, empty)
            };

        let mut frozen = read_wal_file(&dir.join("frozen.wal"))?;
        frozen.retain(|_, e| e.seq > compacted_up_to_seq);
        if frozen.is_empty() && dir.join("frozen.wal").is_file() {
            let _ = fs::remove_file(dir.join("frozen.wal"));
        }

        let active = read_wal_file(&dir.join("active.wal"))?;
        let max_seq = base
            .values()
            .chain(frozen.values())
            .chain(active.values())
            .map(|e| e.seq)
            .max()
            .unwrap_or(compacted_up_to_seq);

        let phase = if frozen.is_empty() {
            CompactionPhase::Idle
        } else {
            CompactionPhase::Frozen
        };

        Ok(Self {
            next_seq: max_seq + 1,
            phase,
            base,
            frozen,
            active,
            staging: None,
            committed_merkle,
            manifest_version,
            compacted_up_to_seq,
            storage_dir: Some(dir.to_path_buf()),
        })
    }

    fn append_wal(&self, key: &[u8], entry: &LsmEntry) -> io::Result<()> {
        if let Some(dir) = &self.storage_dir {
            let wal_path = dir.join("active.wal");
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(wal_path)?;
            f.write_all(&encode_wal_record(key, entry))?;
            f.sync_all()?;
        }
        Ok(())
    }

    pub fn put(&mut self, key: Vec<u8>, value: Vec<u8>) -> Result<u64, String> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let entry = LsmEntry {
            value: Some(value),
            seq,
        };
        self.append_wal(&key, &entry)
            .map_err(|e| format!("WAL append failed: {e}"))?;
        self.active.insert(key, entry);
        Ok(seq)
    }

    pub fn delete(&mut self, key: Vec<u8>) -> Result<u64, String> {
        let seq = self.next_seq;
        self.next_seq += 1;
        let entry = LsmEntry { value: None, seq };
        self.append_wal(&key, &entry)
            .map_err(|e| format!("WAL delete failed: {e}"))?;
        self.active.insert(key, entry);
        Ok(seq)
    }

    pub fn get(&self, key: &[u8]) -> Option<&[u8]> {
        let candidates = [self.active.get(key), self.frozen.get(key), self.base.get(key)];
        let best = candidates
            .into_iter()
            .flatten()
            .max_by_key(|entry| entry.seq)?;
        best.value.as_deref()
    }

    pub fn begin_compact(&mut self) -> Result<bool, String> {
        if self.phase != CompactionPhase::Idle || self.active.is_empty() {
            return Ok(false);
        }
        if let Some(dir) = &self.storage_dir {
            let active_wal = dir.join("active.wal");
            let frozen_wal = dir.join("frozen.wal");
            if active_wal.is_file() {
                fs::rename(&active_wal, &frozen_wal)
                    .map_err(|e| format!("Rename active.wal -> frozen.wal failed: {e}"))?;
            }
            File::create(&active_wal)
                .and_then(|f| f.sync_all())
                .map_err(|e| format!("Recreate active.wal failed: {e}"))?;
        }
        self.frozen = std::mem::take(&mut self.active);
        self.phase = CompactionPhase::Frozen;
        Ok(true)
    }

    pub fn build_snapshot(&mut self) -> Result<bool, String> {
        if self.phase != CompactionPhase::Frozen {
            return Ok(false);
        }
        // Merge base + frozen while preserving tombstone sequences to block zombie resurrection
        let compacted = merge_layer_maps(&self.base, &self.frozen);
        if let Some(dir) = &self.storage_dir {
            let snap_path = dir.join("staging.snap");
            let mk = compute_merkle_root(&compacted);
            let mut f = File::create(&snap_path).map_err(|e| e.to_string())?;
            f.write_all(&mk).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        self.staging = Some(compacted);
        self.phase = CompactionPhase::Staged;
        Ok(true)
    }

    pub fn commit_manifest(&mut self) -> Result<bool, String> {
        if self.phase != CompactionPhase::Staged {
            return Ok(false);
        }
        let Some(staged) = self.staging.take() else {
            return Ok(false);
        };
        let max_frozen_seq = self
            .frozen
            .values()
            .map(|e| e.seq)
            .max()
            .unwrap_or(self.compacted_up_to_seq)
            .max(self.compacted_up_to_seq);
        let new_ver = self.manifest_version + 1;
        let new_merkle = if let Some(dir) = &self.storage_dir {
            let mk = write_manifest_atomic(dir, new_ver, max_frozen_seq, &staged)
                .map_err(|e| format!("Atomic manifest write failed: {e}"))?;
            let _ = fs::remove_file(dir.join("frozen.wal"));
            let _ = fs::remove_file(dir.join("staging.snap"));
            mk
        } else {
            compute_merkle_root(&staged)
        };

        self.base = staged;
        self.frozen.clear();
        self.committed_merkle = new_merkle;
        self.manifest_version = new_ver;
        self.compacted_up_to_seq = max_frozen_seq;
        self.phase = CompactionPhase::Idle;
        Ok(true)
    }

    pub fn crash_and_recover(&mut self) -> Result<(), String> {
        if let Some(dir) = self.storage_dir.clone() {
            let recovered = Self::open_dir(&dir)
                .map_err(|e| format!("Disk crash recovery failed: {e}"))?;
            *self = recovered;
            return Ok(());
        }
        self.staging = None;
        self.phase = if self.frozen.is_empty() {
            CompactionPhase::Idle
        } else {
            CompactionPhase::Frozen
        };
        Ok(())
    }

    pub fn verify_merkle_integrity(&self) -> bool {
        self.committed_merkle == compute_merkle_root(&self.base)
    }
}

#[inline]
fn lsm_rng_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn lsm_rng_f64(state: &mut u64) -> f64 {
    ((lsm_rng_next(state) >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Scaled 20-key, 50-op randomized crash-recovery chaos fuzzer mirroring Oracle #3.
pub fn fuzz_scaled_lsm(
    trials: usize,
    ops_per_trial: usize,
    num_keys: usize,
    seed: u64,
) -> (usize, usize) {
    let mut rng = seed ^ 0x5A17_C0DE_1234_5678;
    let mut total_steps = 0usize;
    let mut failures = 0usize;

    for _ in 0..trials {
        let mut store = LsmDeltaStore::new_in_memory();
        let mut truth: BTreeMap<Vec<u8>, Option<Vec<u8>>> = BTreeMap::new();

        for _ in 0..ops_per_trial {
            total_steps += 1;
            let roll = lsm_rng_f64(&mut rng);
            if roll < 0.55 {
                let k = ((lsm_rng_next(&mut rng) as usize) % num_keys)
                    .to_string()
                    .into_bytes();
                let choice = (lsm_rng_next(&mut rng) % 4) as i32;
                if choice == 0 {
                    let _ = store.delete(k.clone());
                    truth.insert(k, None);
                } else {
                    let v = format!("val_{choice}").into_bytes();
                    let _ = store.put(k.clone(), v.clone());
                    truth.insert(k, Some(v));
                }
            } else if roll < 0.72 {
                let _ = store.begin_compact();
            } else if roll < 0.85 {
                let _ = store.build_snapshot();
            } else if roll < 0.94 {
                let _ = store.commit_manifest();
            } else if store.phase != CompactionPhase::Idle {
                let _ = store.crash_and_recover();
            }

            let mut ok = store.verify_merkle_integrity();
            if ok {
                for k_i in 0..num_keys {
                    let k = k_i.to_string().into_bytes();
                    let expected = truth.get(&k).and_then(|o| o.as_deref());
                    if store.get(&k) != expected {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                failures += 1;
                break;
            }
        }
    }

    (total_steps, failures)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk_backed_wal_survives_mid_staged_crash_with_zero_lost_writes() {
        let dir = std::env::temp_dir().join(format!(
            "meridian_lsm_crash_test_{}_{}",
            std::process::id(),
            17
        ));
        let _ = fs::remove_dir_all(&dir);

        {
            let mut store = LsmDeltaStore::open_dir(&dir).unwrap();
            store.put(b"k0".to_vec(), b"v1".to_vec()).unwrap();
            store.put(b"k1".to_vec(), b"v1".to_vec()).unwrap();
            assert!(store.begin_compact().unwrap());
            assert!(store.build_snapshot().unwrap());
            assert!(store.commit_manifest().unwrap());

            // Write new data + delete k1, freeze & stage, plus concurrent write into active WAL
            store.put(b"k0".to_vec(), b"v2".to_vec()).unwrap();
            store.delete(b"k1".to_vec()).unwrap();
            assert!(store.begin_compact().unwrap());
            assert!(store.build_snapshot().unwrap());
            // Concurrent write arrives while compaction is Staged
            store.put(b"k2".to_vec(), b"live_concurrent".to_vec()).unwrap();
            // Simulate hard crash before commit_manifest (staging.snap orphaned, manifest still v1)!
            drop(store);
        }

        // Reopen cleanly from disk WAL + manifest.bin
        let mut recovered = LsmDeltaStore::open_dir(&dir).unwrap();
        assert_eq!(recovered.phase, CompactionPhase::Frozen);
        assert!(recovered.verify_merkle_integrity());
        assert_eq!(recovered.get(b"k0"), Some(b"v2".as_slice()));
        assert_eq!(recovered.get(b"k1"), None); // No zombie resurrection!
        assert_eq!(recovered.get(b"k2"), Some(b"live_concurrent".as_slice()));

        // Finish compaction cleanly after reboot
        assert!(recovered.build_snapshot().unwrap());
        assert!(recovered.commit_manifest().unwrap());
        assert_eq!(recovered.get(b"k0"), Some(b"v2".as_slice()));
        assert_eq!(recovered.get(b"k1"), None);
        assert_eq!(recovered.get(b"k2"), Some(b"live_concurrent".as_slice()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scaled_lsm_fuzzer_10k_steps_zero_failures() {
        let (steps, failures) = fuzz_scaled_lsm(200, 50, 20, 42);
        assert_eq!(steps, 10_000);
        assert_eq!(failures, 0);
    }
}
