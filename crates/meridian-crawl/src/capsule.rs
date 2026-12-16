//! `/.well-known/webindex` Signed Site Capsule (`MWI1` v1) + Hashcash micro-PoW.
//!
//! Cryptographic signing boundary: Phase B uses domain-separated constant-time
//! keyed BLAKE2b-256 over canonical digest & capsule metadata (zero external crates),
//! cleanly isolated so Ed25519 keys swap in without touching the `MWI1` layout.

use meridian_compress::crypto::blake2b;

pub const MWI1_MAGIC: &[u8; 4] = b"MWI1";
pub const MWI1_VERSION: u8 = 1;
const MIN_HEADER_LEN: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebIndexCapsule {
    pub domain: String,
    pub canonical_url: String,
    pub epoch: u64,
    pub timestamp_unix: u64,
    pub passage_chunks: Vec<String>,
    pub content_digest: [u8; 32],
    pub pow_nonce: u64,
    pub pow_bits: u8,
    pub publisher_key_id: [u8; 32],
    pub signature: [u8; 32],
}

#[inline]
fn ct_eq32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

pub fn normalize_capsule_domain(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let stripped = lower.strip_prefix("www.").unwrap_or(&lower);
    stripped.trim_end_matches('.').to_string()
}

pub fn compute_content_digest(domain: &str, canonical_url: &str, chunks: &[String]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + domain.len() + canonical_url.len() + chunks.len() * 64);
    buf.extend_from_slice(b"MWI1-DOC");
    buf.extend_from_slice(&(domain.len() as u16).to_le_bytes());
    buf.extend_from_slice(domain.as_bytes());
    buf.extend_from_slice(&(canonical_url.len() as u16).to_le_bytes());
    buf.extend_from_slice(canonical_url.as_bytes());
    buf.extend_from_slice(&(chunks.len() as u16).to_le_bytes());
    for chunk in chunks {
        buf.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        buf.extend_from_slice(chunk.as_bytes());
    }
    let d = blake2b(&buf, 32);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

#[inline]
pub fn leading_zero_bits(hash: &[u8; 32]) -> u32 {
    let mut zeros = 0u32;
    for &b in hash {
        if b == 0 {
            zeros += 8;
        } else {
            zeros += b.leading_zeros();
            break;
        }
    }
    zeros
}

fn pow_hash(domain: &str, content_digest: &[u8; 32], epoch: u64, nonce: u64) -> [u8; 32] {
    let mut buf = Vec::with_capacity(8 + 2 + domain.len() + 32 + 8 + 8);
    buf.extend_from_slice(b"MWI1-POW");
    buf.extend_from_slice(&(domain.len() as u16).to_le_bytes());
    buf.extend_from_slice(domain.as_bytes());
    buf.extend_from_slice(content_digest);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&nonce.to_le_bytes());
    let d = blake2b(&buf, 32);
    let mut out = [0u8; 32];
    out.copy_from_slice(&d);
    out
}

/// Mine a Hashcash micro-PoW nonce with at least `required_bits` leading zero bits.
pub fn mine_hashcash(
    domain: &str,
    content_digest: &[u8; 32],
    epoch: u64,
    required_bits: u8,
) -> (u64, u64) {
    let req = (required_bits as u32).min(64);
    let mut base = Vec::with_capacity(8 + 2 + domain.len() + 32 + 8 + 8);
    base.extend_from_slice(b"MWI1-POW");
    base.extend_from_slice(&(domain.len() as u16).to_le_bytes());
    base.extend_from_slice(domain.as_bytes());
    base.extend_from_slice(content_digest);
    base.extend_from_slice(&epoch.to_le_bytes());
    let nonce_off = base.len();
    base.extend_from_slice(&0u64.to_le_bytes());

    let mut nonce = 0u64;
    loop {
        base[nonce_off..nonce_off + 8].copy_from_slice(&nonce.to_le_bytes());
        let d = blake2b(&base, 32);
        let arr: &[u8; 32] = d.as_slice().try_into().unwrap();
        if leading_zero_bits(arr) >= req {
            return (nonce, nonce + 1);
        }
        nonce += 1;
    }
}

pub fn verify_hashcash(
    domain: &str,
    content_digest: &[u8; 32],
    epoch: u64,
    nonce: u64,
    required_bits: u8,
) -> bool {
    let h = pow_hash(domain, content_digest, epoch, nonce);
    leading_zero_bits(&h) >= (required_bits as u32)
}

impl WebIndexCapsule {
    #[allow(clippy::too_many_arguments)]
    pub fn build_and_sign(
        domain: String,
        canonical_url: String,
        epoch: u64,
        timestamp_unix: u64,
        passage_chunks: Vec<String>,
        pow_bits: u8,
        publisher_secret: &[u8; 32],
    ) -> Result<(Self, u64), String> {
        if domain.is_empty() || domain.len() > u16::MAX as usize {
            return Err("Invalid domain length".into());
        }
        if canonical_url.is_empty() || canonical_url.len() > u16::MAX as usize {
            return Err("Invalid canonical URL length".into());
        }
        if passage_chunks.len() > u16::MAX as usize {
            return Err("Too many passage chunks".into());
        }

        let key_d = blake2b(
            &[b"MWI1-PUB".as_slice(), publisher_secret.as_slice()].concat(),
            32,
        );
        let mut publisher_key_id = [0u8; 32];
        publisher_key_id.copy_from_slice(&key_d);

        let content_digest = compute_content_digest(&domain, &canonical_url, &passage_chunks);
        let (pow_nonce, hashes_tried) =
            mine_hashcash(&domain, &content_digest, epoch, pow_bits);

        let mut cap = Self {
            domain,
            canonical_url,
            epoch,
            timestamp_unix,
            passage_chunks,
            content_digest,
            pow_nonce,
            pow_bits,
            publisher_key_id,
            signature: [0u8; 32],
        };
        cap.sign_capsule(publisher_secret);
        Ok((cap, hashes_tried))
    }

    fn compute_sig(&self, publisher_secret: &[u8; 32]) -> [u8; 32] {
        let mut buf = Vec::with_capacity(160 + self.domain.len() + self.canonical_url.len());
        buf.extend_from_slice(b"MWI1-SIG");
        buf.extend_from_slice(publisher_secret);
        buf.extend_from_slice(&self.publisher_key_id);
        buf.extend_from_slice(&self.content_digest);
        buf.extend_from_slice(&self.epoch.to_le_bytes());
        buf.extend_from_slice(&self.timestamp_unix.to_le_bytes());
        buf.extend_from_slice(&self.pow_nonce.to_le_bytes());
        buf.push(self.pow_bits);
        buf.extend_from_slice(&(self.domain.len() as u16).to_le_bytes());
        buf.extend_from_slice(self.domain.as_bytes());
        buf.extend_from_slice(&(self.canonical_url.len() as u16).to_le_bytes());
        buf.extend_from_slice(self.canonical_url.as_bytes());
        let d = blake2b(&buf, 32);
        let mut sig = [0u8; 32];
        sig.copy_from_slice(&d);
        sig
    }

    pub fn sign_capsule(&mut self, publisher_secret: &[u8; 32]) {
        self.signature = self.compute_sig(publisher_secret);
    }

    pub fn verify_signature(&self, publisher_secret: &[u8; 32]) -> bool {
        let expected = self.compute_sig(publisher_secret);
        ct_eq32(&self.signature, &expected)
    }

    pub fn verify_integrity(
        &self,
        min_pow_bits: u8,
        publisher_secret: &[u8; 32],
    ) -> Result<(), String> {
        let expected_digest =
            compute_content_digest(&self.domain, &self.canonical_url, &self.passage_chunks);
        if !ct_eq32(&self.content_digest, &expected_digest) {
            return Err("Capsule content digest mismatch".into());
        }
        let req_bits = min_pow_bits.max(self.pow_bits);
        if !verify_hashcash(
            &self.domain,
            &self.content_digest,
            self.epoch,
            self.pow_nonce,
            req_bits,
        ) {
            return Err("Capsule Hashcash micro-PoW verification failed".into());
        }
        if !self.verify_signature(publisher_secret) {
            return Err("Capsule publisher signature verification failed".into());
        }
        Ok(())
    }

    /// Public origin verification for remote `/.well-known/webindex` capsules fetched over HTTPS.
    ///
    /// Enforces strict domain binding, non-empty chunks/signature, content-digest equality, and Hashcash PoW.
    pub fn verify_public_origin(
        &self,
        expected_domain: &str,
        min_pow_bits: u8,
    ) -> Result<(), String> {
        let cap_dom = normalize_capsule_domain(&self.domain);
        let exp_dom = normalize_capsule_domain(expected_domain);
        if cap_dom.is_empty() || exp_dom.is_empty() || cap_dom != exp_dom {
            return Err(format!(
                "Capsule domain mismatch: got '{cap_dom}', expected '{exp_dom}'"
            ));
        }
        if self.passage_chunks.is_empty() {
            return Err("Capsule must contain at least one passage chunk".into());
        }
        if ct_eq32(&self.signature, &[0u8; 32]) {
            return Err("Capsule missing publisher signature".into());
        }
        let expected_digest =
            compute_content_digest(&self.domain, &self.canonical_url, &self.passage_chunks);
        if !ct_eq32(&self.content_digest, &expected_digest) {
            return Err("Capsule content digest mismatch".into());
        }
        let req_bits = min_pow_bits.max(self.pow_bits);
        if !verify_hashcash(
            &self.domain,
            &self.content_digest,
            self.epoch,
            self.pow_nonce,
            req_bits,
        ) {
            return Err("Capsule Hashcash micro-PoW verification failed".into());
        }
        Ok(())
    }

    pub fn serialize(&self) -> Result<Vec<u8>, String> {
        if self.domain.len() > u16::MAX as usize
            || self.canonical_url.len() > u16::MAX as usize
            || self.passage_chunks.len() > u16::MAX as usize
        {
            return Err("Capsule field exceeds MWI1 u16 length bound".into());
        }
        let mut out = Vec::with_capacity(
            MIN_HEADER_LEN + self.domain.len() + self.canonical_url.len() + 64,
        );
        out.extend_from_slice(MWI1_MAGIC);
        out.push(MWI1_VERSION);
        out.extend_from_slice(&self.epoch.to_le_bytes());
        out.extend_from_slice(&self.timestamp_unix.to_le_bytes());
        out.extend_from_slice(&self.pow_nonce.to_le_bytes());
        out.push(self.pow_bits);
        out.extend_from_slice(&self.publisher_key_id);
        out.extend_from_slice(&self.content_digest);
        out.extend_from_slice(&self.signature);
        out.extend_from_slice(&(self.domain.len() as u16).to_le_bytes());
        out.extend_from_slice(self.domain.as_bytes());
        out.extend_from_slice(&(self.canonical_url.len() as u16).to_le_bytes());
        out.extend_from_slice(self.canonical_url.as_bytes());
        out.extend_from_slice(&(self.passage_chunks.len() as u16).to_le_bytes());
        for chunk in &self.passage_chunks {
            if chunk.len() > u32::MAX as usize {
                return Err("Passage chunk exceeds u32 bound".into());
            }
            out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
            out.extend_from_slice(chunk.as_bytes());
        }
        Ok(out)
    }

    pub fn deserialize(blob: &[u8]) -> Result<Self, String> {
        if blob.len() < MIN_HEADER_LEN + 2 {
            return Err("MWI1 blob shorter than header".into());
        }
        if &blob[0..4] != MWI1_MAGIC {
            return Err("Invalid MWI1 magic".into());
        }
        if blob[4] != MWI1_VERSION {
            return Err(format!("Unsupported MWI1 version: {}", blob[4]));
        }
        let epoch = u64::from_le_bytes(blob[5..13].try_into().unwrap());
        let timestamp_unix = u64::from_le_bytes(blob[13..21].try_into().unwrap());
        let pow_nonce = u64::from_le_bytes(blob[21..29].try_into().unwrap());
        let pow_bits = blob[29];
        let publisher_key_id: [u8; 32] = blob[30..62].try_into().unwrap();
        let content_digest: [u8; 32] = blob[62..94].try_into().unwrap();
        let signature: [u8; 32] = blob[94..126].try_into().unwrap();

        let mut pos = 126usize;
        let dom_len = read_u16(blob, &mut pos)? as usize;
        let domain = read_str(blob, &mut pos, dom_len)?;
        let url_len = read_u16(blob, &mut pos)? as usize;
        let canonical_url = read_str(blob, &mut pos, url_len)?;
        let chunk_count = read_u16(blob, &mut pos)? as usize;
        let mut passage_chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            let clen = read_u32(blob, &mut pos)? as usize;
            passage_chunks.push(read_str(blob, &mut pos, clen)?);
        }
        if pos != blob.len() {
            return Err("Trailing bytes in MWI1 blob".into());
        }
        Ok(Self {
            domain,
            canonical_url,
            epoch,
            timestamp_unix,
            passage_chunks,
            content_digest,
            pow_nonce,
            pow_bits,
            publisher_key_id,
            signature,
        })
    }
}

fn read_u16(blob: &[u8], pos: &mut usize) -> Result<u16, String> {
    if *pos + 2 > blob.len() {
        return Err("Unexpected EOF reading u16".into());
    }
    let val = u16::from_le_bytes([blob[*pos], blob[*pos + 1]]);
    *pos += 2;
    Ok(val)
}

fn read_u32(blob: &[u8], pos: &mut usize) -> Result<u32, String> {
    if *pos + 4 > blob.len() {
        return Err("Unexpected EOF reading u32".into());
    }
    let val = u32::from_le_bytes([blob[*pos], blob[*pos + 1], blob[*pos + 2], blob[*pos + 3]]);
    *pos += 4;
    Ok(val)
}

fn read_str(blob: &[u8], pos: &mut usize, len: usize) -> Result<String, String> {
    if *pos + len > blob.len() {
        return Err("Unexpected EOF reading UTF-8 string".into());
    }
    let s = std::str::from_utf8(&blob[*pos..*pos + len])
        .map_err(|_| "Invalid UTF-8 in MWI1 string".to_string())?
        .to_string();
    *pos += len;
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capsule_mine_sign_serialize_and_tamper_detection() {
        let secret = [0x42u8; 32];
        let (cap, tries) = WebIndexCapsule::build_and_sign(
            "indie.example.org".into(),
            "https://indie.example.org/posts/kernel-notes".into(),
            1,
            1_765_000_000,
            vec![
                "Measuring page cache miss latency on NVMe drives.".into(),
                "Raw trace buffers show 14 us p99 tail behavior.".into(),
            ],
            14,
            &secret,
        )
        .unwrap();
        assert!(tries >= 1);

        let wire = cap.serialize().unwrap();
        assert_eq!(&wire[0..4], b"MWI1");
        let back = WebIndexCapsule::deserialize(&wire).unwrap();
        assert_eq!(cap, back);
        assert!(back.verify_integrity(14, &secret).is_ok());

        // Tampering chunk content must invalidate content digest & signature
        let mut tampered_chunk = back.clone();
        tampered_chunk.passage_chunks[0].push_str(" buy now");
        assert!(tampered_chunk.verify_integrity(14, &secret).is_err());

        // Swapping nonce breaks Hashcash PoW
        let mut bad_pow = back.clone();
        bad_pow.pow_nonce ^= 1;
        assert!(bad_pow.verify_integrity(14, &secret).is_err());

        // Wrong secret rejects publisher signature
        let wrong_secret = [0x99u8; 32];
        assert!(back.verify_integrity(14, &wrong_secret).is_err());
    }

    #[test]
    fn public_origin_capsule_rejects_wrong_domain_and_tampering() {
        let secret = [0x77u8; 32];
        let (cap, _) = WebIndexCapsule::build_and_sign(
            "www.Journal.Example".into(),
            "https://journal.example/2026/study".into(),
            2,
            1_770_000_000,
            vec!["Verified open-access experiment details.".into()],
            10,
            &secret,
        )
        .unwrap();

        assert!(cap.verify_public_origin("journal.example", 10).is_ok());
        assert!(cap.verify_public_origin("evil.example", 10).is_err());
        assert!(cap.verify_public_origin("journal.example", 24).is_err());

        let mut tampered = cap.clone();
        tampered.passage_chunks[0].push_str(" altered");
        assert!(tampered.verify_public_origin("journal.example", 10).is_err());
    }
}
