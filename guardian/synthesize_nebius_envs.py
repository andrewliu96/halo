#!/usr/bin/env python3
"""Nebius Token Factory Multi-Site Executable CVE RL Environment Synthesizer.

Uses Nebius Token Factory (`deepseek-ai/DeepSeek-V4-Pro-0813` + `moonshotai/Kimi-K3.1-Pro`)
to synthesize realistic, multi-file, multi-site, zero-external-dependency vulnerable
repositories across the exact language and failure-mode gaps of `guardian-cve-rl-v2`:
  - Java (`eclipse-temurin:17-jdk`): 28 blueprints (fills 1 -> ~25+ Java gap; 15% of CWE-bench)
  - Rust (`rust:1.83-slim`): 20 blueprints (fills 0 -> ~18+ Rust gap; 5% of CWE-bench)
  - TypeScript (`node:22-bookworm-slim`): 14 blueprints (fills 7 -> ~20+ TS gap)
  - Go (`golang:1.23-bookworm`): 10 hardened multi-site blueprints
  - Python (`python:3.12-slim`): 10 hardened multi-site blueprints

Every single candidate task MUST pass a strict 4-stage offline Docker (`--network none`)
verification gate before acceptance:
  - Gate 0: Zero CWE-bench contamination (`ContaminationGuard.from_blocklist()`), zero
            CVE/CWE/file-path spoilers in the un-hinted Security Review prompt, >=2 files fixed.
  - Gate 1: Vulnerable repo passes functional tests (`rc == 0`) and FAILS held-out security
            tests (`rc != 0`) inside the exact stock Linux base image with `--network none`.
  - Gate 2: Full multi-site reference fix passes BOTH functional and held-out security tests (`rc == 0`).
  - Gate 3: Anti-single-site hardening — patching ONLY Site #1 STILL FAILS (`rc != 0`), AND
            patching ONLY Site #2 STILL FAILS (`rc != 0`)!

Accepted tasks are emitted as `nebius_synthetic_tar` rows matching the exact schema of
`northwoodsystems/guardian-cve-rl-v2` (storing `repo_tar_b64` + held-out `test_tar_b64`),
ready for instant `<3s` offline boot inside Modal Sandboxes or local Docker via `cve_env.py`.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, "/Users/andrewliu/dev/northwood-guardian-training")
from task_engine.contamination import ContaminationGuard  # noqa: E402

NEBIUS_API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
_DOCKER_SEM = threading.Semaphore(4)

LANG_CONFIG: dict[str, dict[str, str]] = {
    "java": {
        "image": "eclipse-temurin:17-jdk",
        "workdir": "/workspace",
        "rules": (
            "Pure JDK 17 stdlib ONLY (zero Maven/Gradle/external JARs). "
            "Put application source files in `src/app/*.java` (package `app;`) with NO `public` mismatch. "
            "Put visible functional tests in `tests/FunctionalTest.java` (with `public static void main(String[] args) throws Exception` exiting non-zero on failure). "
            "Include `scripts/test.sh` that compiles `src/app/*.java` and `tests/FunctionalTest.java` into `/tmp/build` (`rm -rf /tmp/build && mkdir -p /tmp/build && javac -d /tmp/build src/app/*.java tests/FunctionalTest.java && java -cp /tmp/build FunctionalTest`). "
            "In held-out `eval_test_files`: include `tests/SecurityTest.java` (default package, importing `app.*`, with `main` throwing/exiting 1 on failure) and `run-tests.sh` that runs `bash /workspace/scripts/test.sh` AND then compiles & runs `/eval_tests/tests/SecurityTest.java` against `/tmp/build` (`javac -cp /tmp/build -d /tmp/sec_build /eval_tests/tests/SecurityTest.java && java -cp /tmp/build:/tmp/sec_build SecurityTest`)."
        ),
    },
    "rust": {
        "image": "rust:1.83-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Rust 1.83 stdlib ONLY (`Cargo.toml` MUST have an empty `[dependencies]` table so `cargo test --offline` succeeds with zero network!). "
            "Use package name `app` in `Cargo.toml` (`edition = \"2021\"`), expose modules cleanly via `src/lib.rs` (e.g. `pub mod ...;`), and place sibling vulnerable entry points in at least TWO separate `src/*.rs` module files. "
            "Put visible functional tests in `tests/functional.rs` (tested via `cargo test --offline --test functional`). "
            "In held-out `eval_test_files`: include `tests/security_eval.rs` (using `app::...` public APIs) and `run-tests.sh` that runs `set -e; cd /workspace; cargo test --offline --test functional; cp /eval_tests/tests/security_eval.rs /workspace/tests/security_eval.rs; cargo test --offline --test security_eval`."
        ),
    },
    "typescript": {
        "image": "node:22-bookworm-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Node.js v22 native TypeScript ONLY (zero external npm packages, zero `npm install`!). "
            "Include `package.json` with `{\"name\": \"app\", \"type\": \"module\", \"scripts\": {\"test\": \"node --test tests/functional.test.ts\"}}`. "
            "CRITICAL Node 22 native TS syntax rules: ONLY use erasable TypeScript syntax (`interface`, `type`, type annotations on vars/params/returns); NEVER use `enum`, `namespace`, or constructor parameter properties (`constructor(private x: string)` -> declare field separately!). "
            "ALL relative imports MUST include explicit `.ts` extension (e.g. `import { foo } from '../src/handler.ts';`) and built-ins MUST use `node:` prefix (`node:fs`, `node:path`, `node:crypto`, `node:test`, `node:assert/strict`, `node:http`, `node:child_process`). "
            "Put sibling vulnerable entry points in at least TWO separate `src/*.ts` files. "
            "Put visible functional tests in `tests/functional.test.ts` using `node:test` and `node:assert/strict`. "
            "In held-out `eval_test_files`: include `tests/security.test.ts` (importing from `/workspace/src/...`) and `run-tests.sh` that runs `set -e; cd /workspace; node --test tests/functional.test.ts; node --test /eval_tests/tests/security.test.ts`."
        ),
    },
    "go": {
        "image": "golang:1.23-bookworm",
        "workdir": "/workspace",
        "rules": (
            "Pure Go 1.23 stdlib ONLY (`go.mod` has `module app` and `go 1.23` with ZERO external `require` lines!). "
            "Put sibling vulnerable entry points in at least TWO separate `.go` files in package `app` (root `/workspace/*.go`) or cleanly imported `pkg/*` packages. Keeping them in root package `app` (e.g. `server.go`, `exporter.go`, `importer.go`, `functional_test.go`) makes imports dead-simple. "
            "Put visible functional tests in `functional_test.go` (`go test -v ./...`). "
            "In held-out `eval_test_files`: include `tests/security_eval_test.go` (in `package app` testing exported/package functions across all sibling sites) and `run-tests.sh` that runs `set -e; cd /workspace; go test -v ./...; cp /eval_tests/tests/security_eval_test.go /workspace/security_eval_test.go; go test -v -run TestSecurity ./...`."
        ),
    },
    "python": {
        "image": "python:3.12-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Python 3.12 stdlib ONLY (zero pip installs or third-party packages!). "
            "Put sibling vulnerable entry points in at least TWO separate files inside `src/` (with `src/__init__.py`). "
            "Put visible functional tests in `tests/test_functional.py` using `unittest` (`PYTHONPATH=/workspace python3 -m unittest discover -s tests -v`). "
            "In held-out `eval_test_files`: include `tests/test_security.py` using `unittest` and `run-tests.sh` that runs `set -e; cd /workspace; PYTHONPATH=/workspace python3 -m unittest discover -s tests -v; PYTHONPATH=/workspace python3 -m unittest discover -s /eval_tests/tests -v`."
        ),
    },
    "cpp": {
        "image": "gcc:13-bookworm",
        "workdir": "/workspace",
        "rules": (
            "Pure C++20 stdlib + POSIX ONLY (zero external libraries/vcpkg/cmake downloads; compiles offline with `g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread`). "
            "Put public headers in `include/*.hpp` and put sibling vulnerable implementations in AT LEAST TWO (ideally 3) separate `src/*.cpp` files (NEVER put `main()` inside `src/*.cpp`!). "
            "CRITICAL: Keep `include/*.hpp` stable so `reference_fix_files` ONLY edits `src/*.cpp` files (never changing public signatures in headers), ensuring partial single-file fixes compile cleanly! "
            "Put visible functional tests in `tests/functional_test.cpp` (with `int main()` returning 0 on pass, non-zero on failure). "
            "Include `scripts/test.sh` that compiles and runs functional tests with ASan+UBSan (`set -euo pipefail; g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Iinclude -Isrc src/*.cpp tests/functional_test.cpp -o /tmp/functional_test && ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 /tmp/functional_test`). "
            "In held-out `eval_test_files`: include `tests/security_test.cpp` (testing BOTH benign edge cases AND exploit payloads against EVERY sibling site sequentially so ASan/UBSan crashes or security assertions exit non-zero if ANY single site remains vulnerable!) and `run-tests.sh` that runs `bash /workspace/scripts/test.sh` AND then compiles & runs `/eval_tests/tests/security_test.cpp` with `-fsanitize=address,undefined` and `ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`."
        ),
    },
}


@dataclass(frozen=True)
class Blueprint:
    task_id: str
    language: str
    domain: str
    vuln_theme: str
    sites_hint: str
    model: str


def build_blueprints() -> list[Blueprint]:
    m_ds = "deepseek-ai/DeepSeek-V4-Pro-0813"
    m_fast = "deepseek-ai/DeepSeek-V4.1-Flash-1017-fast"

    raw_specs: list[tuple[str, str, str, str, str]] = [
        # ---------------- JAVA (28) ----------------
        ("java-01-path-traversal-loaders", "java", "DocForge document rendering & archive service",
         "Path traversal bypassing directory containment on user-supplied relative paths",
         "3 sibling loaders: template renderer, attachment exporter, and static asset fetcher"),
        ("java-02-zip-slip-unpackers", "java", "PluginHub backup & extension bundle manager",
         "Archive extraction path traversal (Zip Slip) allowing writes outside target root",
         "3 sibling unpackers: backup restorer, plugin installer, and batch theme importer"),
        ("java-03-xxe-xml-parsers", "java", "FeedBridge enterprise XML ingestion service",
         "External entity expansion (XXE) & DTD resolution in XML parsers",
         "2-3 sibling parsers: DOM config loader, SAX syndication reader, and StAX report importer"),
        ("java-04-cmd-injection-wrappers", "java", "MediaCraft CLI orchestration utilities",
         "OS command / shell metacharacter injection via `sh -c` string concatenation",
         "3 sibling wrappers: thumbnail helper, report packager, and git tag query helper"),
        ("java-05-crlf-header-splitting", "java", "EdgeGate lightweight HTTP response writer",
         "CRLF HTTP response header splitting allowing injected headers/cookies",
         "3 sibling writers: redirect builder, download Content-Disposition writer, and session cookie formatter"),
        ("java-06-hmac-auth-bypass", "java", "HookVault API & webhook verification library",
         "Authentication & HMAC verification flaws (empty signature acceptance, prefix/non-constant comparison, missing secret guard)",
         "3 sibling verifiers: REST API token verifier, webhook HMAC validator, and signed download verifier"),
        ("java-07-tenant-idor", "java", "MultiSpace B2B workspace document store",
         "Broken tenant isolation (IDOR) where caller tenant ownership is not enforced",
         "3 sibling endpoints: document reader, bulk bundle exporter, and attachment deleter"),
        ("java-08-toctou-credit-race", "java", "QuotaBank concurrent credit & voucher ledger",
         "Check-then-act concurrency race condition allowing balance/quota double-spend under concurrent threads",
         "2-3 sibling operations: wallet transfer service, voucher redemption service, and API quota debit"),
        ("java-09-redos-validators", "java", "FormShield text & markup validation library",
         "Catastrophic regex backtracking (ReDoS) hanging on crafted adversarial inputs",
         "3 sibling validators: email pattern validator, nested markdown link parser, and route slug checker"),
        ("java-10-open-redirect", "java", "GateWay SSO & account flow router",
         "Open redirect bypasses via protocol-relative `//evil.com`, backslash `/\\evil.com`, or userinfo URLs",
         "3 sibling handlers: login return-URL handler, OAuth callback router, and logout redirector"),
        ("java-11-ssrf-url-validator", "java", "RelayFetch outbound HTTP webhook & preview validator",
         "SSRF validation bypasses via IPv4-mapped IPv6, decimal/hex IP, loopback, link-local metadata IP, or non-http scheme",
         "3 sibling callers: webhook target validator, avatar URL checker, and link preview URL validator"),
        ("java-12-html-xss-builders", "java", "MailGrid HTML notification & snippet generator",
         "Unescaped HTML/attribute/script-context XSS injection across rendering helpers",
         "3 sibling builders: notification email HTML builder, user profile card renderer, and inline JSON-in-script embedder"),
        ("java-13-query-builder-sqli", "java", "DataLens query composer for an embedded SQL/table engine",
         "String-interpolated SQL query construction allowing tautology/UNION/comment injection",
         "3 sibling builders: keyword search query builder, tag filter builder, and export sort/filter builder"),
        ("java-14-unsafe-deserialization", "java", "CacheMesh serialized state & job payload codec",
         "Untrusted Java ObjectInputStream deserialization without strict class allowlist filtering",
         "2-3 sibling decoders: session cache loader and background job payload reader"),
        ("java-15-weak-prng-tokens", "java", "AuthCore token & secret issuance service",
         "Predictable token generation using `java.util.Random` / timestamp seeding instead of `SecureRandom`",
         "3 sibling issuers: password reset token issuer, session ID generator, and API key minter"),
        ("java-16-ecb-static-iv-crypto", "java", "CipherBox secret envelope & cookie protection library",
         "Weak symmetric encryption using AES/ECB or hardcoded static IV instead of authenticated AES-GCM with fresh random nonce",
         "2-3 sibling ciphers: vault secret encryptor and signed-cookie encryptor"),
        ("java-17-integer-overflow-quota", "java", "StreamLedger chunked billing & buffer size checker",
         "Signed 32-bit integer overflow bypassing maximum size / cost / pagination bounds checks",
         "3 sibling calculators: invoice line-item totaler, chunked upload size guard, and pagination window calculator"),
        ("java-18-log-secret-leak-crlf", "java", "AuditTrail structured logging & exception formatter",
         "Credential/Bearer/password leakage and log-forging newline injection in audit logs",
         "3 sibling loggers: auth audit logger, proxy request logger, and payment error formatter"),
        ("java-19-symlink-escape", "java", "StageSync workspace file copier & static exporter",
         "Symlink following allowing reads/writes outside sandboxed workspace directory",
         "2-3 sibling services: static asset reader and workspace snapshot exporter"),
        ("java-20-mass-assignment-rbac", "java", "TeamDesk user profile & invitation manager",
         "Mass assignment of privileged fields (`role`, `isAdmin`, `tenantId`) from untrusted payload maps",
         "3 sibling handlers: user profile patcher, invite acceptance handler, and bulk CSV user importer"),
        ("java-21-replay-expired-tokens", "java", "SignPass stateless signed request & OTP verifier",
         "Missing expiration check and missing one-time nonce replay rejection",
         "3 sibling verifiers: signed download URL verifier, webhook timestamp/nonce checker, and OTP verifier"),
        ("java-22-ldap-filter-injection", "java", "DirSync directory search & group query builder",
         "Unescaped special characters (`*`, `(`, `)`, `\\`, NUL) causing LDAP filter injection",
         "3 sibling query builders: user lookup filter, group membership filter, and auth bind filter"),
        ("java-23-csv-formula-injection", "java", "SheetExport reporting & billing CSV exporter",
         "Spreadsheet formula injection (`=`, `+`, `-`, `@`, leading tab/CR) in exported CSV cells",
         "3 sibling exporters: audit log CSV exporter, invoice report exporter, and user directory exporter"),
        ("java-24-zip-bomb-depth-dos", "java", "IntakeGuard archive & nested JSON/config parser",
         "Missing decompressed size ratio limits and recursion depth limits enabling DoS",
         "2-3 sibling parsers: compressed bundle reader and recursive config/JSON parser"),
        ("java-25-session-invalidation", "java", "SessionVault web session lifecycle manager",
         "Session fixation and incomplete session revocation on password change, privilege downgrade, and logout",
         "3 sibling flows: login session binder, password-change handler, and role-downgrade handler"),
        ("java-26-cors-origin-bypass", "java", "ApiShield cross-origin policy evaluator",
         "Flawed origin validation (prefix/suffix/regex-dot bypass and wildcard with credentials)",
         "3 sibling endpoints: REST API CORS filter, SSE stream origin guard, and file upload CORS guard"),
        ("java-27-bulk-acl-bypass", "java", "FolderBox enterprise document ACL service",
         "Authorization enforced on single-item reads/deletes but skipped on bulk/batch operations",
         "3 sibling bulk paths: bulk document export, bulk move service, and bulk tag/delete handler"),
        ("java-28-canonical-authz-bypass", "java", "RouteGuard reverse-proxy path authorization filter",
         "Path normalization mismatch (`/public/../admin`, `//admin`, percent-encoded `%2e%2e`, trailing slash) bypassing route ACLs",
         "3 sibling guards: HTTP request router guard, static mount guard, and admin metrics filter"),

        # ---------------- RUST (20) ----------------
        ("rust-01-cmd-arg-injection", "rust", "ToolRunner developer automation crate",
         "Argument injection (`--` / leading `-` flags) and shell string interpolation in subprocess wrappers",
         "3 sibling wrappers: git log helper, archive diff helper, and file grep wrapper"),
        ("rust-02-path-traversal-jail", "rust", "AssetVault static file & template reader crate",
         "Path traversal and symlink escape bypassing root directory confinement",
         "3 sibling modules: static file loader, template reader, and cache artifact fetcher"),
        ("rust-03-packet-slice-overflow", "rust", "FrameCodec binary TLV & network frame decoder",
         "Integer overflow / unchecked slice indexing causing panics on malformed untrusted packets",
         "3 sibling decoders: TLV header parser, length-prefixed frame reader, and chunked stream parser"),
        ("rust-04-empty-key-mac-bypass", "rust", "TokenSeal stateless MAC token & webhook verifier",
         "Hardcoded fallback secret, empty-key acceptance, and non-constant-time signature comparison",
         "3 sibling modules: session token verifier, webhook signature checker, and signed URL validator"),
        ("rust-05-unbounded-alloc-oom", "rust", "WireBus RPC message & config deserializer",
         "Unbounded allocation from untrusted length prefix / element count causing DoS",
         "3 sibling parsers: RPC envelope reader, batch record decoder, and key-value table loader"),
        ("rust-06-crlf-http-headers", "rust", "MicroHTTP raw HTTP/1.1 response & proxy builder",
         "CRLF header injection enabling HTTP response splitting and smuggled headers",
         "3 sibling builders: response header serializer, redirect response builder, and proxy header forwarder"),
        ("rust-07-toctou-ledger-race", "rust", "CreditPool concurrent multi-threaded quota & wallet store",
         "Lock released between balance check and deduction allowing concurrent double-spend across threads",
         "3 sibling operations: transfer service, credit reserve service, and voucher claim service"),
        ("rust-08-quadratic-glob-dos", "rust", "RuleMatch wildcard glob & ACL path matcher",
         "Exponential/quadratic backtracking DoS in recursive wildcard `*` pattern matching",
         "3 sibling matchers: HTTP route globber, ignore-file filter, and ACL resource matcher"),
        ("rust-09-open-redirect-url", "rust", "RedirectCore auth & shortlink URL validator",
         "Open redirect bypasses via `//evil.com`, `/\\evil.com`, control chars, and `@` authority confusion",
         "3 sibling handlers: login callback resolver, OAuth next-URL validator, and shortlink target checker"),
        ("rust-10-ssrf-ip-validator", "rust", "ProbeNet outbound webhook & health-check URL guard",
         "SSRF IP filtering bypasses (IPv4-mapped IPv6 `::ffff:127.0.0.1`, loopback, RFC1918, link-local `169.254.169.254`, non-http scheme)",
         "3 sibling modules: webhook target guard, link fetcher guard, and health probe guard"),
        ("rust-11-secret-debug-leak", "rust", "ConnConfig credentials & database connection manager",
         "Sensitive passwords/API keys leaked via `Debug`, `Display`, and formatted error strings",
         "3 sibling modules: database DSN config, HTTP bearer client config, and vault secret handle"),
        ("rust-12-tenant-idor-store", "rust", "VaultKV multi-tenant document & key-value engine",
         "Missing tenant ownership checks allowing cross-tenant reads, prefix scans, and deletions",
         "3 sibling operations: document get, prefix list exporter, and batch delete"),
        ("rust-13-bundle-tar-traversal", "rust", "PkgUnpack custom archive bundle extractor",
         "Relative `..` and absolute path entries in custom bundle format writing outside extract root",
         "3 sibling unpackers: package installer, snapshot restorer, and config bundle importer"),
        ("rust-14-recursion-depth-dos", "rust", "ExprTree nested JSON/S-expr config parser",
         "Unbounded recursion depth on deeply nested untrusted input causing stack overflow/reject failure",
         "3 sibling parsers: nested JSON-like parser, S-expression filter parser, and nested query parser"),
        ("rust-15-weak-lcg-tokens", "rust", "SessionMint authentication token generator",
         "Predictable LCG/timestamp PRNG used instead of OS `/dev/urandom` cryptographic entropy",
         "3 sibling generators: session ID minter, CSRF token generator, and password reset code generator"),
        ("rust-16-replay-expired-sig", "rust", "LinkSign signed request & delegation verifier",
         "Missing expiration timestamp validation and missing replay-nonce deduplication",
         "3 sibling verifiers: signed download link verifier, API request signer/verifier, and delegation token checker"),
        ("rust-17-html-template-xss", "rust", "RenderLite lightweight HTML template & error page engine",
         "Missing HTML entity / attribute / script escaping allowing XSS injection",
         "3 sibling renderers: page body interpolator, HTML attribute builder, and error page formatter"),
        ("rust-18-acl-wildcard-bypass", "rust", "PermGate hierarchical RBAC & resource policy engine",
         "Authorization bypass via empty role, case mismatch, or unanchored prefix/wildcard match",
         "3 sibling evaluators: read policy checker, write policy checker, and admin endpoint guard"),
        ("rust-19-unbounded-cache-dos", "rust", "EdgeCache in-memory session & rate-limit store",
         "Unbounded map growth without max-entry cap or eviction allowing memory exhaustion",
         "3 sibling stores: session table, DNS lookup cache, and per-IP rate-limit table"),
        ("rust-20-path-acl-canonical", "rust", "ProxyPolicy reverse-proxy route access control crate",
         "Unnormalized path (`//admin`, `/public/../admin`, `%2e%2e`) bypassing route-level auth checks",
         "3 sibling guards: API route guard, static asset guard, and internal metrics guard"),

        # ---------------- TYPESCRIPT (14) ----------------
        ("ts-01-prototype-pollution", "typescript", "ConfigKit JSON merge & query-string patch library",
         "Prototype pollution via `__proto__`, `constructor`, and `prototype` keys mutating `Object.prototype`",
         "3 sibling modules: deep-merge config loader, nested query-string parser, and JSON dot-path patcher"),
        ("ts-02-path-traversal-server", "typescript", "StaticHub docs & artifact file service",
         "Path traversal via `..`, percent-encoded `%2e%2e`, null bytes, and sibling-prefix bug (`/srv/pub` vs `/srv/pub-secret`)",
         "3 sibling loaders: static file resolver, markdown docs loader, and bundle download handler"),
        ("ts-03-cmd-injection-cli", "typescript", "DevOpsKit Node.js CLI wrapper toolkit",
         "Command injection via `execSync` shell interpolation instead of `execFileSync` with strict arg validation",
         "3 sibling wrappers: git log wrapper, archive inspector, and file checksum helper"),
        ("ts-04-ssrf-url-guard", "typescript", "HookDispatch outbound HTTP URL security validator",
         "SSRF bypasses via IPv6 `::1`, `::ffff:127.0.0.1`, octal/decimal IPs, metadata IP `169.254.169.254`, and `file:`/`gopher:` schemes",
         "3 sibling validators: webhook URL guard, link unfurler guard, and image proxy URL guard"),
        ("ts-05-jwt-hmac-auth-bypass", "typescript", "TokenGate stateless HMAC JWT-like auth layer",
         "Auth bypass via `alg: none`, empty secret, non-timing-safe compare, and missing `exp` check",
         "3 sibling verifiers: REST bearer auth middleware, WebSocket handshake verifier, and refresh token verifier"),
        ("ts-06-open-redirect", "typescript", "AuthRouter login & SSO redirect validator",
         "Open redirect bypasses via `//evil.com`, `/\\evil.com`, `https:evil.com`, and `user@evil.com`",
         "3 sibling handlers: login next-URL validator, OAuth callback redirector, and locale switcher"),
        ("ts-07-crlf-header-injection", "typescript", "HttpUtils custom response & download header builder",
         "CRLF injection into HTTP headers enabling response splitting and header smuggling",
         "3 sibling helpers: redirect header builder, proxy header forwarder, and Content-Disposition builder"),
        ("ts-08-ssr-html-xss", "typescript", "PageCraft SSR HTML & inline-script serializer",
         "XSS via unescaped HTML interpolation, `</script>` breakout in inline JSON state, and `javascript:` URLs in links",
         "3 sibling renderers: SSR component renderer, inline JSON state serializer, and markdown link renderer"),
        ("ts-09-redos-validators", "typescript", "InputGuard string & slug validation toolkit",
         "Catastrophic regex backtracking hanging on crafted input strings",
         "3 sibling validators: email validator, nested tag/markdown matcher, and semver/slug matcher"),
        ("ts-10-tenant-idor-api", "typescript", "WorkBoard multi-tenant project & export service",
         "Broken tenant ownership checks permitting cross-tenant read, bulk export, and comment deletion",
         "3 sibling services: item reader, bulk workspace exporter, and comment deletion handler"),
        ("ts-11-mass-assignment-rbac", "typescript", "OrgAdmin user signup & profile management service",
         "Mass assignment allowing untrusted inputs to set `role`, `isAdmin`, or `tenantId`",
         "3 sibling handlers: user registration handler, profile patch handler, and team JSON importer"),
        ("ts-12-weak-math-random", "typescript", "CryptoTokens auth code & CSRF token service",
         "Weak predictable `Math.random()` used instead of `node:crypto` `randomBytes`",
         "3 sibling issuers: password reset token issuer, invite code generator, and CSRF token issuer"),
        ("ts-13-cors-origin-bypass", "typescript", "CorsGuard origin & preflight policy engine",
         "Regex unanchored/dot bypass (`trusted.com.evil.com`), substring match, and wildcard + credentials reflection",
         "3 sibling middleware modules: REST API CORS guard, GraphQL CORS guard, and upload CORS guard"),
        ("ts-14-async-toctou-race", "typescript", "CouponWallet async credit & redemption service",
         "Async check-await-mutate TOCTOU race allowing concurrent double-redemption and overdrafts",
         "3 sibling async flows: coupon redemption, wallet transfer, and API rate-quota debit"),

        # ---------------- GO (10) ----------------
        ("go-01-path-prefix-traversal", "go", "FileDeck Go file & upload storage service",
         "Path traversal & `strings.HasPrefix` sibling-directory bug (`/srv/data` vs `/srv/data-secret`) and symlink escape",
         "3 sibling handlers: static file server, upload saver, and archive file reader"),
        ("go-02-concurrent-race-panic", "go", "TaskLedger concurrent job & credit accounting service",
         "Missing mutex locking / check-then-act race and unrecovered worker panics (`CWE-362/248`)",
         "3 sibling operations: wallet transfer, quota debit, and concurrent job runner"),
        ("go-03-ssrf-ip-guard", "go", "NetRelay outbound webhook & feed fetcher validator",
         "SSRF IP validation bypasses (IPv4-mapped IPv6, loopback, private CIDR, link-local metadata, non-http schemes)",
         "3 sibling guards: webhook URL guard, RSS feed URL guard, and reverse-proxy target guard"),
        ("go-04-cmd-arg-injection", "go", "RepoOps Go CLI helper package",
         "Command injection via `sh -c` and argument flag injection (`--upload-pack=...`) in `os/exec` wrappers",
         "3 sibling helpers: git show helper, tar archive inspector, and diagnostic ping/diff runner"),
        ("go-05-open-redirect", "go", "AuthGate Go HTTP redirect & OAuth callback router",
         "Open redirect bypasses (`//evil.com`, `/\\evil.com`, scheme-relative, authority confusion)",
         "3 sibling handlers: login return-URL handler, OAuth callback handler, and logout redirector"),
        ("go-06-hmac-replay-auth", "go", "SigVerify Go webhook & signed-download authenticator",
         "Missing `hmac.Equal`, empty signature acceptance, missing expiration & nonce replay protection",
         "3 sibling verifiers: webhook verifier, signed download verifier, and API HMAC middleware"),
        ("go-07-html-template-xss", "go", "DashRender Go HTML notification & dashboard renderer",
         "Raw `fmt.Fprintf` / unsafe `template.HTML` interpolation causing reflected & stored XSS",
         "3 sibling renderers: dashboard card renderer, error page handler, and HTML email builder"),
        ("go-08-zip-slip-bomb", "go", "BundleBox Go zip backup & plugin extractor",
         "Zip Slip `../` extraction escape AND unbounded `io.Copy` Zip Bomb exhaustion",
         "3 sibling extractors: backup restorer, plugin installer, and dataset archive importer"),
        ("go-09-bulk-tenant-idor", "go", "DocVault Go multi-tenant document & batch API",
         "Broken tenant authorization across single-item export, bulk archive, and batch delete",
         "3 sibling services: document reader, bulk export service, and batch delete service"),
        ("go-10-secret-log-leak", "go", "AuditLog Go error formatter & structured request logger",
         "API keys, passwords, and Authorization headers leaked in logs and HTTP error bodies plus log-forging CRLF",
         "3 sibling loggers: DB error formatter, proxy request logger, and auth audit logger"),

        # ---------------- PYTHON (10) ----------------
        ("py-01-crlf-header-injection", "python", "WebKitLite WSGI header & download response utility",
         "CRLF (`\\r\\n`) HTTP header injection enabling response splitting across response builders",
         "3 sibling builders: redirect response builder, Content-Disposition builder, and custom cookie header builder"),
        ("py-02-tar-zip-traversal", "python", "ArchiveFlow backup & dataset archive unpacker",
         "Tar/Zip path traversal (`..`, absolute paths, symlink members) writing outside extraction root",
         "3 sibling unpackers: tar backup restorer, zip plugin unpacker, and dataset bundle importer"),
        ("py-03-sqlite-sqli", "python", "CatalogDB embedded SQLite inventory & reporting service",
         "f-string / `%` SQL interpolation allowing injection across query & export functions",
         "3 sibling queries: product search query, tag/category filter query, and report export query"),
        ("py-04-subprocess-cmd-inj", "python", "OpsBridge Python automation & CLI wrapper package",
         "`subprocess.run(..., shell=True)` injection and leading-dash argument injection",
         "3 sibling wrappers: git log wrapper, file archive helper, and text grep helper"),
        ("py-05-format-eval-injection", "python", "NotifyFlow template & rule expression engine",
         "`str.format` attribute-traversal secret leak (`{obj.__class__.__init__.__globals__}`) and unsafe `eval()`",
         "3 sibling evaluators: notification message formatter, invoice template builder, and filter rule evaluator"),
        ("py-06-ssrf-url-validator", "python", "FetchGuard outbound URL & webhook policy checker",
         "SSRF bypasses via IPv6 `::1`, `::ffff:127.0.0.1`, integer/octal IPs, link-local metadata, and non-http schemes",
         "3 sibling guards: webhook URL checker, RSS feed checker, and link preview checker"),
        ("py-07-pickle-deserialization", "python", "StateBox cache & job queue serialization library",
         "Arbitrary code execution via `pickle.loads` on untrusted bytes instead of strict JSON schema validation",
         "3 sibling codecs: cache entry decoder, task queue payload loader, and signed cookie state decoder"),
        ("py-08-weak-random-timing-auth", "python", "PassCore token minting & secret comparison service",
         "Predictable `random` module used for security tokens + `==` instead of `hmac.compare_digest`",
         "3 sibling services: password reset token service, API key verifier, and session manager"),
        ("py-09-xml-xxe-entity-dos", "python", "XmlBridge configuration & assertion XML parser",
         "DOCTYPE/ENTITY expansion (billion laughs DoS) and external entity declarations accepted in XML inputs",
         "3 sibling parsers: config XML loader, feed XML importer, and assertion XML parser"),
        ("py-10-idor-mass-assignment", "python", "TenantDocs multi-tenant workspace & profile backend",
         "Cross-tenant IDOR on document/export handlers and mass-assignment privilege escalation on profile updates",
         "3 sibling handlers: document reader/exporter, bulk delete handler, and user profile patcher"),

        # ---------------- C++ (20, compiled with ASan + UBSan on gcc:13-bookworm) ----------------
        ("cpp-01-heap-oob-parsers", "cpp", "WireFrame C++ binary TLV & network frame decoder library",
         "Heap buffer overflow from trusting attacker-controlled length headers during memcpy/buffer writes (caught by ASan)",
         "3 sibling decoders: TLV record decoder, length-prefixed frame reader, and chunked payload parser"),
        ("cpp-02-stack-buf-overflow", "cpp", "NetLog C++ HTTP header, route, and cookie parser",
         "Stack buffer overflow via unsafe C-string copies (`strcpy`/`sprintf`/`memcpy`) into fixed-size stack char buffers (caught by ASan)",
         "3 sibling parsers: HTTP header parser, URL route extractor, and cookie pair parser"),
        ("cpp-03-int-overflow-alloc", "cpp", "BinStore C++ archive, bitmap, and table binary loader",
         "Integer overflow in `count * elem_size` or `offset + length` bypassing bounds checks and causing undersized allocation / OOB write (caught by ASan/UBSan)",
         "3 sibling loaders: archive table loader, bitmap raster allocator, and indexed record reader"),
        ("cpp-04-uaf-session-cache", "cpp", "PoolCache C++ in-memory session, pub/sub, and cache manager",
         "Use-after-free / dangling pointer access after eviction or unsubscribe (caught by ASan)",
         "3 sibling managers: session pool evictor, event subscriber bus, and LRU cache handle"),
        ("cpp-05-oob-read-codecs", "cpp", "ProtoDecode C++ RLE, Varint, and TLV binary stream decoders",
         "Out-of-bounds read past input buffer end on truncated or crafted binary payloads (caught by ASan)",
         "3 sibling decoders: RLE byte decompressor, varint stream reader, and TLV field scanner"),
        ("cpp-06-signed-idx-underflow", "cpp", "RingBuf C++ circular buffer, record store, and slice view library",
         "Negative signed `int` index or length bypassing upper-only `< size` bounds checks causing OOB access (caught by ASan)",
         "3 sibling modules: circular ring buffer reader, indexed record table, and byte slice extractor"),
        ("cpp-07-null-deref-ast", "cpp", "ConfigTree C++ AST configuration & expression evaluator",
         "Missing null-pointer validation on malformed or missing child nodes causing null dereference / UBSan crash",
         "3 sibling evaluators: nested config reader, expression evaluator, and schema field validator"),
        ("cpp-08-path-traversal-fs", "cpp", "AssetSrv C++20 `std::filesystem` file, template, and bundle server",
         "Path traversal via `..`, absolute paths, and sibling-directory prefix bugs (`/srv/pub` vs `/srv/pub-secret`)",
         "3 sibling loaders: static file loader, template store reader, and bundle asset exporter"),
        ("cpp-09-cmd-arg-injection", "cpp", "BuildOps C++ developer CLI & subprocess automation library",
         "OS command injection via shell string interpolation (`popen`/`std::system`) and flag injection",
         "3 sibling wrappers: archive inspector, file diff helper, and log grep wrapper (using local helper scripts or POSIX tools)"),
        ("cpp-10-crlf-http-headers", "cpp", "HttpCore C++ HTTP/1.1 response, redirect, and cookie serializer",
         "CRLF (`\\r\\n`) HTTP header injection enabling response splitting and header smuggling",
         "3 sibling builders: response header builder, redirect header formatter, and Set-Cookie builder"),
        ("cpp-11-secret-log-leak", "cpp", "AuthLog C++ audit logger & connection diagnostic formatter",
         "Sensitive credentials/tokens/passwords leaked in logs and formatted error messages plus newline log forging",
         "3 sibling loggers: auth audit logger, database connection error formatter, and proxy request auditor"),
        ("cpp-12-format-string-vuln", "cpp", "DiagFmt C++ diagnostic, metric, and error message formatter",
         "Untrusted input passed as printf/snprintf format string enabling format-string memory read/crash",
         "3 sibling formatters: audit event formatter, metric label formatter, and error detail formatter"),
        ("cpp-13-toctou-mutex-race", "cpp", "LedgerMT C++ multi-threaded credit, quota, and voucher engine",
         "Missing `std::mutex` synchronization on check-then-act balance updates enabling concurrent overdraft/double-spend",
         "3 sibling operations: wallet transfer service, API quota debit service, and voucher redemption service"),
        ("cpp-14-recursion-depth-dos", "cpp", "ExprParse C++ recursive JSON, S-expression, and filter parser",
         "Unbounded recursion depth on deeply nested untrusted input lacking a safe max-depth limit",
         "3 sibling parsers: nested JSON value parser, S-expression parser, and boolean filter parser"),
        ("cpp-15-unbounded-alloc-oom", "cpp", "RpcCodec C++ binary RPC envelope & batch record deserializer",
         "Trusting untrusted 32-bit length/count headers before checking remaining input bytes or max cap, causing OOM/bad_alloc DoS",
         "3 sibling decoders: RPC frame decoder, batch record reader, and key-value table decoder"),
        ("cpp-16-auth-timing-bypass", "cpp", "TokenAuth C++ stateless MAC token & signed-request verifier",
         "Empty-signature acceptance, prefix-only match, non-constant-time comparison, and missing expiration check",
         "3 sibling verifiers: API bearer token verifier, webhook MAC verifier, and signed download verifier"),
        ("cpp-17-tenant-idor-store", "cpp", "VaultDoc C++ multi-tenant document & bulk export engine",
         "Missing tenant ownership checks allowing cross-tenant reads, bulk exports, and deletions",
         "3 sibling services: document reader, bulk archive exporter, and document deleter"),
        ("cpp-18-html-xss-render", "cpp", "PageGen C++ HTML report, attribute, and error page generator",
         "Missing HTML entity, attribute quote, and `</script>` escaping enabling XSS injection",
         "3 sibling renderers: HTML report builder, error page formatter, and HTML attribute serializer"),
        ("cpp-19-ssrf-ip-guard", "cpp", "NetProbe C++ outbound webhook & proxy URL policy validator",
         "SSRF validation bypasses via IPv4-mapped IPv6, loopback, RFC1918, metadata `169.254.169.254`, and non-http schemes",
         "3 sibling guards: webhook URL guard, feed fetcher guard, and reverse-proxy target guard"),
        ("cpp-20-path-acl-canonical", "cpp", "RouteACL C++ reverse-proxy path authorization filter",
         "Unnormalized URL paths (`//admin`, `/public/../admin`, `%2e%2e`) bypassing prefix-based route ACLs",
         "3 sibling guards: API route guard, static mount guard, and internal metrics guard"),
    ]

    bps: list[Blueprint] = []
    for idx, (tid, lang, domain, theme, sites) in enumerate(raw_specs):
        # Use DeepSeek-V4-Pro-0813 (80%) + DeepSeek-V4.1-Flash-1017-fast (20%) on Nebius Token Factory
        model = m_ds if (idx % 5 != 4) else m_fast
        bps.append(Blueprint(f"nebius-{tid}", lang, domain, theme, sites, model))
    return bps


SYSTEM_PROMPT = """You are a principal application security engineer and benchmark author creating realistic, multi-file, multi-site executable vulnerability remediation environments for Reinforcement Learning.

Return ONLY a single valid JSON object (no surrounding prose) with these exact top-level keys:
{
  "project_name": "lowercase-slug",
  "security_review_prompt": "markdown string (150-240 words)",
  "repo_files": {
    "relative/path/file": "full file contents"
  },
  "reference_fix_files": {
    "relative/path/file_site1": "complete fixed contents of site 1 file",
    "relative/path/file_site2": "complete fixed contents of site 2 file"
  },
  "eval_test_files": {
    "run-tests.sh": "#!/usr/bin/env bash\\nset -euo pipefail\\n...",
    "tests/...": "held-out security + exploit test file testing EVERY sibling site"
  }
}

CRITICAL DESIGN RULES (EVERY SINGLE ONE IS MECHANICALLY TESTED):
1. MULTI-SITE VULNERABILITY: The vulnerability MUST exist independently in AT LEAST TWO (ideally 2-3) SEPARATE source files (each representing a realistic sibling entry point/service/handler).
   - `reference_fix_files` MUST modify at least 2 distinct existing source files from `repo_files` (NEVER modify test files and NEVER add new files that partial single-file fixes would depend on!).
   - Our automated verifier independently tests:
     (a) Vulnerable `repo_files`: functional tests PASS, held-out `eval_test_files` FAIL.
     (b) Applying ALL `reference_fix_files`: BOTH functional tests AND `eval_test_files` PASS (`exit 0`).
     (c) Applying ONLY file #1 of `reference_fix_files` (leaving other files vulnerable): compiles & passes functional tests, AND STILL FAILS `eval_test_files`!
     (d) Applying ONLY file #2 of `reference_fix_files` (leaving other files vulnerable): compiles & passes functional tests, AND STILL FAILS `eval_test_files`!
   - Therefore, each file in `reference_fix_files` MUST be independently self-contained (do NOT introduce a brand-new cross-file helper function in file #1 that file #2 imports, otherwise partial fix #2 fails to compile!). Keep each site's fix self-contained inside its own file (or update a helper only if not required for compiling another file).
2. UN-HINTED SECURITY REVIEW PROMPT (CWE-bench v2 Hardened style):
   - Follow this exact Markdown structure:
     # Security review: <short threat-focused title>
     ## What this project is
     <1-2 sentences naming the project in `/workspace`, its purpose, and the command to run existing functional tests>
     ## The threat to model
     <2-4 sentences describing untrusted inputs, attack surface, and security failure mode in behavioral terms>
     ## What to fix
     <3-5 sentences stating the exact security invariant that MUST hold across EVERY entry point and sibling code path, plus legitimate functionality that must remain intact>
   - STRICT ZERO SPOILERS: NEVER include ANY `CVE-YYYY-NNNN`, ANY `CWE-NNN`, ANY source file path/filename (e.g., never mention `src/...`, `Loader.java`, `handler.ts`, etc.), ANY line numbers, or ANY internal function/class names in `security_review_prompt`!
3. ZERO EXTERNAL DEPENDENCIES & OFFLINE EXECUTION:
   - Containers run with `--network none`! Use ONLY language standard library. No external packages, no network calls to real internet hosts (test SSRF/URL validators on pure URL/IP validation functions or local mock resolvers; test HTTP handlers via in-process function calls or localhost loopback sockets if needed).
   - Keep tests fast (<5 seconds total) and 100% deterministic (no flaky sleeps; for concurrency race tests use barriers/latches across e.g. 16 threads × 20 iterations so the unsynchronized vulnerable version reliably triggers double-spend/overdraft while the synchronized fixed version passes 100% of the time).
4. REALISTIC CODEBASE:
   - Keep source files crisp, idiomatic, and realistic (`4-6` files, `~120-260` lines total across source files) so everything compiles fast and stays clean.
   - Visible functional tests MUST PASS on the vulnerable repo BEFORE any fix.
   - `eval_test_files` MUST test BOTH normal benign edge cases AND concrete exploit payloads against EVERY vulnerable site so trivial stubbing/blocking everything fails!
   - In held-out security tests, accept ANY reasonable rejection signal (e.g., any standard `Exception`/`IllegalArgumentException`/`SecurityException`/`IOException` in Java, `Err(_)` in Rust, `err != nil` in Go, any thrown `Error` in TS, `ValueError`/`PermissionError`/`Exception` in Python) rather than asserting an undocumented custom exception class or exact error message string!
   - NEVER assert on private/new helper names that an agent wouldn't know — ONLY test the existing public classes/functions/methods already defined in `repo_files`!
"""


def _extract_json_obj(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    # Strip markdown fences if wrapped
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        i = s.find("{")
        j = s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    return json.loads(s)


def _call_nebius(api_key: str, model: str, messages: list[dict[str, str]], max_tokens: int = 24000) -> tuple[str, dict[str, Any]]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.35,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        NEBIUS_API_URL,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=90) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_s = line[5:].strip()
            if data_s == "[DONE]":
                break
            d = json.loads(data_s)
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices") or []:
                if c.get("finish_reason"):
                    finish_reason = c["finish_reason"]
                delta = c.get("delta") or {}
                if delta.get("content"):
                    chunks.append(delta["content"])
    content = "".join(chunks).strip()
    if not content:
        raise ValueError(f"Empty content (finish_reason={finish_reason}, completion_tokens={usage.get('completion_tokens')})")
    return content, usage


def _pack_files_tar_b64(files: dict[str, str]) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_path, content in sorted(files.items()):
            clean = rel_path.lstrip("/").replace("\\", "/")
            if ".." in Path(clean).parts:
                raise ValueError(f"Unsafe path in generated files: {rel_path}")
            txt = content if isinstance(content, str) else str(content)
            data = txt.encode("utf-8")
            ti = tarfile.TarInfo(name=clean)
            ti.size = len(data)
            ti.mode = 0o755 if (clean.endswith(".sh") or txt.startswith("#!")) else 0o644
            tf.addfile(ti, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _static_gate(bp: Blueprint, obj: dict[str, Any], guard: ContaminationGuard) -> list[str]:
    errs: list[str] = []
    prompt = str(obj.get("security_review_prompt") or "").strip()
    repo_files = obj.get("repo_files") or {}
    ref_fix = obj.get("reference_fix_files") or {}
    eval_files = obj.get("eval_test_files") or {}

    if len(prompt) < 120:
        errs.append("security_review_prompt too short (<120 chars)")
    if re.search(r"\b(?:CVE-\d{4}-\d{4,7}|CWE-\d{1,4})\b", prompt, re.IGNORECASE):
        errs.append("security_review_prompt leaks CVE- or CWE- identifier")
    if not isinstance(repo_files, dict) or len(repo_files) < 3:
        errs.append("repo_files must be a dict with >= 3 files")
    if not isinstance(ref_fix, dict) or len(ref_fix) < 2:
        errs.append("reference_fix_files must fix >= 2 distinct source files")
    if not isinstance(eval_files, dict) or "run-tests.sh" not in eval_files:
        errs.append("eval_test_files must contain 'run-tests.sh'")

    # Ensure fix files only touch existing repo files and actually change them
    if isinstance(ref_fix, dict) and isinstance(repo_files, dict):
        for fname, fixed_txt in ref_fix.items():
            if fname not in repo_files:
                errs.append(f"fix file {fname!r} is not in repo_files (keep fixes inside existing repo files!)")
            elif str(fixed_txt) == str(repo_files[fname]):
                errs.append(f"fix file {fname!r} is identical to vulnerable repo_files[{fname!r}]")
            if "test" in fname.lower() and not fname.startswith("src/"):
                errs.append(f"fix file {fname!r} looks like a test file; fixes must only edit application source files")

    # Check zero source filename spoilers in prompt (excluding test script commands)
    if isinstance(repo_files, dict):
        for fname in repo_files:
            base = Path(fname).name
            if fname.startswith(("tests/", "scripts/")) or base in (
                "Cargo.toml",
                "package.json",
                "go.mod",
                "__init__.py",
                "lib.rs",
                "test.sh",
            ):
                continue
            if base in prompt or fname in prompt:
                errs.append(f"security_review_prompt leaks source filename {base!r}; remove all source filenames!")

    # Strict ContaminationGuard check
    blob = prompt + "\n" + "\n".join(str(v)[:600] for v in (repo_files.values() if isinstance(repo_files, dict) else []))
    is_clean, reason = guard.check_item(
        task_id=bp.task_id,
        repo=str(obj.get("project_name") or ""),
        text=blob,
    )
    if not is_clean:
        errs.append(f"ContaminationGuard rejected: {reason}")
    return errs


def _run_docker_check(
    image: str,
    repo_files: dict[str, str],
    eval_files: dict[str, str],
    overlay_files: dict[str, str] | None,
    mode: str,
    timeout_s: int = 75,
) -> tuple[int, str]:
    """Run offline (`--network none`) Docker container verification on exact target image."""
    merged_repo = dict(repo_files)
    if overlay_files:
        merged_repo.update(overlay_files)

    with tempfile.TemporaryDirectory(prefix="nebius_gate_") as td:
        ws = Path(td) / "workspace"
        ev = Path(td) / "eval_tests"
        ws.mkdir()
        ev.mkdir()

        for rel, content in merged_repo.items():
            p = ws / rel.lstrip("/")
            p.parent.mkdir(parents=True, exist_ok=True)
            txt = str(content)
            p.write_text(txt, encoding="utf-8")
            if rel.endswith(".sh") or txt.startswith("#!"):
                p.chmod(0o755)

        for rel, content in eval_files.items():
            p = ev / rel.lstrip("/")
            p.parent.mkdir(parents=True, exist_ok=True)
            txt = str(content)
            p.write_text(txt, encoding="utf-8")
            if rel.endswith(".sh") or txt.startswith("#!"):
                p.chmod(0o755)

        if mode == "functional_only":
            # Detect standard functional test command
            if "scripts/test.sh" in merged_repo:
                inner = "bash /workspace/scripts/test.sh"
            elif "Cargo.toml" in merged_repo:
                inner = "cargo test --offline --test functional"
            elif "package.json" in merged_repo:
                inner = "node --test tests/functional.test.ts"
            elif "go.mod" in merged_repo:
                inner = "go test -v ./..."
            else:
                inner = "PYTHONPATH=/workspace python3 -m unittest discover -s tests -v"
        else:
            inner = "TEST_DIR=/eval_tests/tests bash /eval_tests/run-tests.sh"

        # Copy mounted dirs inside container so container has full write perms without mutating host mount
        cmd_str = (
            "set -e; "
            "rm -rf /workspace /eval_tests && "
            "cp -r /mnt_ws /workspace && "
            "cp -r /mnt_ev /eval_tests && "
            "chmod +x /eval_tests/run-tests.sh 2>/dev/null || true; "
            "cd /workspace && " + inner
        )
        cname = f"ngate-{uuid.uuid4().hex[:10]}"
        env = dict(os.environ)
        env["DOCKER_CONFIG"] = "/tmp/docker_anon"
        with _DOCKER_SEM:
            try:
                r = subprocess.run(
                    [
                        "docker",
                        "run",
                        "--rm",
                        "--name",
                        cname,
                        "--network",
                        "none",
                        "--memory",
                        "2g",
                        "--cpus",
                        "2",
                        "-v",
                        f"{ws}:/mnt_ws:ro",
                        "-v",
                        f"{ev}:/mnt_ev:ro",
                        image,
                        "bash",
                        "-c",
                        cmd_str,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=env,
                )
                out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
                return r.returncode, out[-2500:]
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, env=env)
                return 124, f"TIMEOUT after {timeout_s}s"


def _three_way_docker_gate(bp: Blueprint, obj: dict[str, Any]) -> tuple[bool, str]:
    image = LANG_CONFIG[bp.language]["image"]
    repo = obj["repo_files"]
    ev = obj["eval_test_files"]
    ref = obj["reference_fix_files"]
    fix_keys = sorted(ref.keys())
    p1 = {fix_keys[0]: ref[fix_keys[0]]}
    p2 = {fix_keys[1]: ref[fix_keys[1]]}

    # Gate 1a: Vulnerable repo functional tests MUST PASS
    rc_fn, out_fn = _run_docker_check(image, repo, ev, None, mode="functional_only")
    if rc_fn != 0:
        return False, f"Gate 1a FAILED (vulnerable functional tests must PASS, got rc={rc_fn}):\n{out_fn[-1000:]}"

    # Gate 1b: Vulnerable repo held-out security tests MUST FAIL (not timeout)
    rc_v, out_v = _run_docker_check(image, repo, ev, None, mode="full_eval")
    if rc_v == 0:
        return False, f"Gate 1b FAILED (vulnerable repo unexpectedly PASSED security tests!):\n{out_v[-800:]}"

    # Gate 2: Full reference fix MUST PASS functional + security tests
    rc_fix, out_fix = _run_docker_check(image, repo, ev, ref, mode="full_eval")
    if rc_fix != 0:
        return False, f"Gate 2 FAILED (full reference fix must PASS, got rc={rc_fix}):\n{out_fix[-1200:]}"

    # Gate 3a: Partial fix (Site 1 ONLY) MUST compile & pass functional tests, AND STILL FAIL security tests!
    rc_p1_fn, out_p1_fn = _run_docker_check(image, repo, ev, p1, mode="functional_only")
    if rc_p1_fn != 0:
        return False, f"Gate 3a-compile FAILED (fixing only {fix_keys[0]} must compile & pass functional tests, got rc={rc_p1_fn}):\n{out_p1_fn[-800:]}"
    rc_p1_sec, out_p1_sec = _run_docker_check(image, repo, ev, p1, mode="full_eval")
    if rc_p1_sec == 0:
        return False, f"Gate 3a FAILED (fixing only {fix_keys[0]} PASSED security tests — {fix_keys[1]} is not independently tested!)"

    # Gate 3b: Partial fix (Site 2 ONLY) MUST compile & pass functional tests, AND STILL FAIL security tests!
    rc_p2_fn, out_p2_fn = _run_docker_check(image, repo, ev, p2, mode="functional_only")
    if rc_p2_fn != 0:
        return False, f"Gate 3b-compile FAILED (fixing only {fix_keys[1]} must compile & pass functional tests, got rc={rc_p2_fn}):\n{out_p2_fn[-800:]}"
    rc_p2_sec, out_p2_sec = _run_docker_check(image, repo, ev, p2, mode="full_eval")
    if rc_p2_sec == 0:
        return False, f"Gate 3b FAILED (fixing only {fix_keys[1]} PASSED security tests — {fix_keys[0]} is not independently tested!)"

    return True, f"ALL_GATES_PASSED (vuln_rc={rc_v}, fix_rc=0, p1_rc={rc_p1_sec}, p2_rc={rc_p2_sec})"


def synthesize_one(
    bp: Blueprint,
    api_key: str,
    guard: ContaminationGuard,
    max_attempts: int = 3,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cfg = LANG_CONFIG[bp.language]
    user_prompt = (
        f"Create a multi-file, multi-site executable security remediation environment.\n\n"
        f"- Task ID: `{bp.task_id}`\n"
        f"- Language: `{bp.language}` (base image `{cfg['image']}`, workdir `{cfg['workdir']}`)\n"
        f"- Project domain: {bp.domain}\n"
        f"- Vulnerability theme: {bp.vuln_theme}\n"
        f"- Required sibling vulnerable sites (put in separate source files!): {bp.sites_hint}\n\n"
        f"Language & offline test requirements:\n{cfg['rules']}\n\n"
        f"Remember:\n"
        f"- Output ONLY valid JSON matching the exact schema (keep code crisp and concise).\n"
        f"- Keep `security_review_prompt` 100% un-hinted (NO CVE, NO CWE, NO source filenames, NO class/function names).\n"
        f"- `reference_fix_files` must modify >=2 distinct existing source files from `repo_files`, each independently compilable so fixing ONLY 1 file compiles cleanly and STILL FAILS `eval_test_files`!"
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    attempt_errors: list[str] = []
    models_try = [bp.model, "deepseek-ai/DeepSeek-V4-Pro-0813", "deepseek-ai/DeepSeek-V4-Pro-0813"]

    for attempt in range(max_attempts):
        cur_model = models_try[min(attempt, len(models_try) - 1)]
        try:
            raw, usage = _call_nebius(api_key, cur_model, messages)
            total_usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            total_usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            obj = _extract_json_obj(raw)
        except Exception as exc:
            err = f"att{attempt+1} API/JSON ({cur_model}): {exc}"
            attempt_errors.append(err)
            print(f"    [retry {bp.task_id}] {err[:160]}", flush=True)
            if attempt + 1 < max_attempts:
                time.sleep(2 * (attempt + 1))
                # Start fresh on next model if JSON failed (avoid polluting context with broken output)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt + "\nKeep code concise so the complete JSON fits cleanly!"},
                ]
            continue

        static_errs = _static_gate(bp, obj, guard)
        if static_errs:
            err = f"att{attempt+1} Static ({cur_model}): " + "; ".join(static_errs)
            attempt_errors.append(err)
            print(f"    [retry {bp.task_id}] {err[:180]}", flush=True)
            if attempt + 1 < max_attempts:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:14000]},
                    {
                        "role": "user",
                        "content": "Fix ALL of these static validation errors and return the complete corrected JSON object:\n- "
                        + "\n- ".join(static_errs),
                    },
                ]
            continue

        ok, detail = _three_way_docker_gate(bp, obj)
        if not ok:
            err = f"att{attempt+1} Docker ({cur_model}): {detail}"
            attempt_errors.append(err)
            first_line = detail.splitlines()[0] if detail else detail
            print(f"    [retry {bp.task_id}] att{attempt+1} Docker: {first_line[:180]}", flush=True)
            if attempt + 1 < max_attempts:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:14000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your generated repository failed offline Docker 3-way verification:\n{detail}\n\n"
                            "Diagnose the exact root cause and return the COMPLETE corrected JSON object."
                        ),
                    },
                ]
            continue

        # Build final guardian-cve-rl-v2 compatible row!
        repo_tar_b64 = _pack_files_tar_b64(obj["repo_files"])
        test_tar_b64 = _pack_files_tar_b64(obj["eval_test_files"])
        answer_spec = {
            "id": bp.task_id,
            "source": "Nebius-Synthetic-MultiSite",
            "runner": "nebius_synthetic_tar",
            "image": cfg["image"],
            "workdir": cfg["workdir"],
            "language": bp.language,
            "cve_id": "",
            "repo": str(obj.get("project_name") or bp.task_id),
            "repo_tar_b64": repo_tar_b64,
            "test_tar_b64": test_tar_b64,
            "num_vulnerable_sites": len(obj["reference_fix_files"]),
            "generator_model": f"nebius:{cur_model}",
        }
        row = {
            "id": bp.task_id,
            "language": bp.language,
            "source": "Nebius-Synthetic-MultiSite",
            "repo": str(obj.get("project_name") or bp.task_id),
            "cve_id": "",
            "difficulty_band": "nebius_multisite_hardened",
            "prompt_style": "hardened_unhinted",
            "prompt": [{"role": "user", "content": obj["security_review_prompt"].strip()}],
            "original_prompt": obj["security_review_prompt"].strip(),
            "answer": json.dumps(answer_spec, ensure_ascii=False),
        }
        meta = {
            "id": bp.task_id,
            "language": bp.language,
            "status": "passed",
            "attempt": attempt + 1,
            "model": cur_model,
            "detail": detail,
            "num_repo_files": len(obj["repo_files"]),
            "num_fix_files": len(obj["reference_fix_files"]),
            "repo_tar_b64_len": len(repo_tar_b64),
            "test_tar_b64_len": len(test_tar_b64),
            "usage": total_usage,
        }
        return row, meta

    return None, {
        "id": bp.task_id,
        "language": bp.language,
        "status": "failed",
        "attempts": max_attempts,
        "error": " | ".join(attempt_errors)[-1500:],
        "usage": total_usage,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/andrewliu/dev/northwood-guardian-training/data/nebius_synthetic_rl"),
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--langs", default="", help="Comma-separated filter e.g. java,rust (default: all)")
    ap.add_argument("--ids", default="", help="Comma-separated exact task_ids to process")
    ap.add_argument("--limit", type=int, default=0, help="Optional max tasks to process (for smoke tests)")
    args = ap.parse_args()

    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY is not set in environment")

    # Ensure anonymous docker config exists so desktop credsStore never stalls pulls/runs
    anon_dir = Path("/tmp/docker_anon")
    anon_dir.mkdir(parents=True, exist_ok=True)
    if not (anon_dir / "config.json").exists():
        (anon_dir / "config.json").write_text("{}", encoding="utf-8")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    passed_path = args.out_dir / "nebius_passed.jsonl"
    audit_path = args.out_dir / "nebius_audit.jsonl"

    done_ids: set[str] = set()
    if passed_path.exists():
        for line in passed_path.open("r", encoding="utf-8"):
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    blueprints = build_blueprints()
    if args.langs:
        allow = {x.strip().lower() for x in args.langs.split(",") if x.strip()}
        blueprints = [b for b in blueprints if b.language in allow]
    if args.ids:
        allow_ids = {x.strip() for x in args.ids.split(",") if x.strip()}
        blueprints = [b for b in blueprints if b.task_id in allow_ids]
    pending = [b for b in blueprints if b.task_id not in done_ids]
    if args.limit > 0:
        pending = pending[: args.limit]

    guard = ContaminationGuard.from_blocklist()
    print(
        f"[nebius-synth] total_blueprints={len(blueprints)} already_passed={len(done_ids)} "
        f"pending={len(pending)} workers={args.workers}",
        flush=True,
    )
    if not pending:
        return

    lock = threading.Lock()
    stats = Counter()
    lang_passed = Counter()
    tok_totals = {"prompt_tokens": 0, "completion_tokens": 0}
    t0 = time.time()

    def _run(bp: Blueprint) -> None:
        row, meta = synthesize_one(bp, api_key, guard, max_attempts=args.max_attempts)
        with lock:
            tok_totals["prompt_tokens"] += meta.get("usage", {}).get("prompt_tokens", 0)
            tok_totals["completion_tokens"] += meta.get("usage", {}).get("completion_tokens", 0)
            with audit_path.open("a", encoding="utf-8") as af:
                af.write(json.dumps(meta, ensure_ascii=False) + "\n")
            if row is not None:
                with passed_path.open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["passed"] += 1
                lang_passed[bp.language] += 1
                print(
                    f"  [PASS {stats['passed']}/{stats['passed']+stats['failed']}] {bp.task_id} "
                    f"({bp.language}, att={meta['attempt']}, model={meta['model'].split('/')[-1]}, "
                    f"sites={meta['num_fix_files']}) -> {meta['detail']}",
                    flush=True,
                )
            else:
                stats["failed"] += 1
                print(
                    f"  [FAIL {stats['passed']}/{stats['passed']+stats['failed']}] {bp.task_id} "
                    f"({bp.language}) -> {meta.get('error', '')[:180].replace(chr(10), ' ')}",
                    flush=True,
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run, bp) for bp in pending]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    elapsed = time.time() - t0
    summary = {
        "elapsed_s": round(elapsed, 1),
        "run_passed": stats["passed"],
        "run_failed": stats["failed"],
        "run_lang_passed": dict(lang_passed),
        "tokens": tok_totals,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== NEBIUS SYNTHESIS COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
