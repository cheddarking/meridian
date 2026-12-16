# Security Policy

## Supported Scope & Alpha Security Posture

Meridian `v0.1.0-alpha` is designed primarily to run **locally on your own machine** (`127.0.0.1:8787`) or across **trusted private/LAN/overlay peers** (such as WireGuard/Tailscale or internal Docker bridge networks).

### Important Operational Warnings

1. **Do NOT expose `meridian_app.server` directly to the public internet without a reverse proxy & access controls:**
   - Endpoints such as `POST /api/peers`, `DELETE /api/peers`, and `POST /api/crawl` mutate your local swarm peer table, trigger outbound network requests, and modify your local hot-delta index.
   - Only bind `meridian start --host 127.0.0.1` on personal machines. If hosting a public demo or bootstrap endpoint, place it behind a rate-limited reverse proxy that blocks or authenticates mutating `POST`/`DELETE` admin endpoints.
2. **Never reuse `docker-compose.yml` example keys on public networks:**
   - The `1111...`, `2222...`, and `3333...` 32-byte keys in [docker-compose.yml](docker-compose.yml) are deterministic **local demo keys** for containerized testing on your own host. Generate fresh random 32-byte keys (`openssl rand -hex 32` or omit `--key-hex` when using `meridian node`) before connecting any node over a shared or public network.
3. **SSRF & Content Safety Boundaries:**
   - Live crawling, link verification, and `/.well-known/webindex` ingestion reject loopback, private RFC1918, link-local, and metadata IP ranges by default via [meridian_app/link_health.py](meridian_app/link_health.py) (including DNS resolution and redirect re-validation).
   - Direct peer `MNET` connections check encrypted handshakes (`onion_ping_rpc`) and validate peer hostnames/IPs, and Local AI synthesis excludes pages flagged by Rust prompt-injection rules (`meridian_rank_detect_prompt_injection`) and avoids `innerHTML` in the browser UI.

## Reporting a Vulnerability

Please **do not open public GitHub issues** for security vulnerabilities that could put running nodes at risk (for example: onion crypto flaws, SSRF bypasses, RCE in FFI/binary parsers, or XSS in the web UI).

- Use **GitHub Private Vulnerability Reporting / Security Advisories** on `https://github.com/cheddarking/meridian/security/advisories/new`.
- Include reproduction steps, affected files or crate versions, and potential impact. We aim to acknowledge reports promptly and release fixes with regression tests.
