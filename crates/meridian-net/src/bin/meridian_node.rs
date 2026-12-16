//! Standalone Rust P2P peer node daemon (`meridian-node`).
//!
//! Loads only its assigned `.mrd2` slice(s) into memory, speaks 2,048-byte `MNET` v1
//! encrypted onion queries and relay hops over TCP, emits a single JSON `"ready"` line,
//! and shuts down gracefully on EOF (stdin closed) or process termination.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use meridian_compress::index::MeridianIndex;
use meridian_net::node::MeridianNode;

struct CliArgs {
    peer_id: u64,
    subnet: u64,
    bind: String,
    advertise_addr: Option<String>,
    key_hex: String,
    shards_dir: PathBuf,
    shards: Vec<u16>,
    mix_jitter_ms: u64,
    allow_public_relays: bool,
    keep_alive: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut peer_id: Option<u64> = None;
    let mut subnet: u64 = 1;
    let mut bind = "127.0.0.1:0".to_string();
    let mut advertise_addr: Option<String> = None;
    let mut key_hex: Option<String> = None;
    let mut shards_dir: Option<PathBuf> = None;
    let mut shards: Vec<u16> = Vec::new();
    let mut mix_jitter_ms: u64 = 4;
    let mut allow_public_relays = false;
    let mut keep_alive = false;

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--peer-id" => {
                let v = args.next().ok_or("Missing value for --peer-id")?;
                peer_id = Some(v.parse::<u64>().map_err(|_| "Invalid --peer-id")?);
            }
            "--subnet" => {
                let v = args.next().ok_or("Missing value for --subnet")?;
                subnet = v.parse::<u64>().map_err(|_| "Invalid --subnet")?;
            }
            "--bind" => {
                bind = args.next().ok_or("Missing value for --bind")?;
            }
            "--advertise-addr" => {
                let v = args.next().ok_or("Missing value for --advertise-addr")?;
                let trimmed = v.trim();
                if trimmed.is_empty() {
                    return Err("--advertise-addr cannot be empty".to_string());
                }
                advertise_addr = Some(trimmed.to_string());
            }
            "--key-hex" => {
                key_hex = Some(args.next().ok_or("Missing value for --key-hex")?);
            }
            "--shards-dir" => {
                let v = args.next().ok_or("Missing value for --shards-dir")?;
                shards_dir = Some(PathBuf::from(v));
            }
            "--shards" => {
                let v = args.next().ok_or("Missing value for --shards")?;
                shards.clear();
                for part in v.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        shards.push(
                            trimmed
                                .parse::<u16>()
                                .map_err(|_| format!("Invalid shard id: {trimmed}"))?,
                        );
                    }
                }
            }
            "--mix-jitter-ms" => {
                let v = args.next().ok_or("Missing value for --mix-jitter-ms")?;
                mix_jitter_ms = v.parse::<u64>().map_err(|_| "Invalid --mix-jitter-ms")?;
            }
            "--allow-public-relays" => {
                allow_public_relays = true;
            }
            "--keep-alive" => {
                keep_alive = true;
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    Ok(CliArgs {
        peer_id: peer_id.ok_or("Missing required --peer-id")?,
        subnet,
        bind,
        advertise_addr,
        key_hex: key_hex.ok_or("Missing required --key-hex")?,
        shards_dir: shards_dir.ok_or("Missing required --shards-dir")?,
        shards,
        mix_jitter_ms,
        allow_public_relays,
        keep_alive,
    })
}

fn decode_hex_key(hex: &str) -> Result<[u8; 32], String> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return Err(format!("Expected 64 hex characters for --key-hex, got {}", trimmed.len()));
    }
    let bytes = trimmed.as_bytes();
    let mut key = [0u8; 32];
    for i in 0..32 {
        let pair = std::str::from_utf8(&bytes[i * 2..(i + 1) * 2])
            .map_err(|_| "Invalid UTF-8 in --key-hex".to_string())?;
        key[i] = u8::from_str_radix(pair, 16)
            .map_err(|_| format!("Invalid hex byte '{pair}' in --key-hex"))?;
    }
    Ok(key)
}

fn resolve_shard_path(base_dir: &Path, shard_id: u16) -> Result<PathBuf, String> {
    let name = format!("shard_{shard_id:02}.mrd2");
    let direct = base_dir.join(&name);
    if direct.is_file() {
        return Ok(direct);
    }
    let nested = base_dir.join("shards").join(&name);
    if nested.is_file() {
        return Ok(nested);
    }
    Err(format!(
        "Could not locate {name} under {}",
        base_dir.display()
    ))
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("meridian-node error: {e}");
            std::process::exit(2);
        }
    };
    let node_key = match decode_hex_key(&cli.key_hex) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("meridian-node error: {e}");
            std::process::exit(2);
        }
    };

    let t0 = Instant::now();
    let total_bytes = AtomicUsize::new(0);
    let mut shard_ids_unique = cli.shards.clone();
    shard_ids_unique.sort_unstable();
    shard_ids_unique.dedup();

    let paths: Vec<(u16, PathBuf)> = shard_ids_unique
        .iter()
        .map(|&sid| match resolve_shard_path(&cli.shards_dir, sid) {
            Ok(p) => (sid, p),
            Err(e) => {
                eprintln!("meridian-node error: {e}");
                std::process::exit(1);
            }
        })
        .collect();

    let mut loaded_map: HashMap<u16, Arc<MeridianIndex>> = HashMap::with_capacity(paths.len());
    if !paths.is_empty() {
        let loaded_pairs: Vec<(u16, MeridianIndex)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(paths.len());
            let bytes_ref = &total_bytes;
            for (sid, path) in &paths {
                let sid_v = *sid;
                let p_ref = path.as_path();
                handles.push(s.spawn(move || {
                    let blob = std::fs::read(p_ref).unwrap_or_else(|e| {
                        panic!("Failed reading {}: {e}", p_ref.display());
                    });
                    bytes_ref.fetch_add(blob.len(), Ordering::Relaxed);
                    let idx = MeridianIndex::deserialize(&blob).unwrap_or_else(|e| {
                        panic!("Failed deserializing shard {sid_v}: {e}");
                    });
                    (sid_v, idx)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("Shard loader worker panicked"))
                .collect()
        });
        for (sid, idx) in loaded_pairs {
            loaded_map.insert(sid, Arc::new(idx));
        }
    }

    let mut node = match MeridianNode::spawn(
        cli.peer_id,
        &cli.bind,
        node_key,
        loaded_map,
        cli.mix_jitter_ms,
        cli.allow_public_relays,
    ) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("meridian-node error binding {}: {e}", cli.bind);
            std::process::exit(1);
        }
    };

    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let shard_json: Vec<String> = shard_ids_unique.iter().map(|s| s.to_string()).collect();
    let advertised = cli
        .advertise_addr
        .as_deref()
        .unwrap_or_else(|| node.addr());
    println!(
        "{{\"event\":\"ready\",\"peer_id\":{},\"subnet\":{},\"addr\":\"{}\",\"bind_addr\":\"{}\",\"shards\":[{}],\"loaded_bytes\":{},\"load_ms\":{:.2}}}",
        cli.peer_id,
        cli.subnet,
        advertised,
        node.addr(),
        shard_json.join(","),
        total_bytes.load(Ordering::Relaxed),
        load_ms,
    );
    let _ = std::io::stdout().flush();

    if cli.keep_alive {
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    } else {
        // Block until parent closes stdin pipe or terminates process cleanly
        let mut buf = Vec::new();
        let _ = std::io::stdin().read_to_end(&mut buf);
    }
    node.shutdown();
}
