#!/usr/bin/env python3
"""Stage 5 CWE-Native Multi-File Hardened App-Audit Environment Synthesizer.

Synthesizes 180 deep, realistic, multi-file (`>= 8` repo files including realistic benign
support/distractor modules), un-hinted, 4-gate offline-Docker-verified security audit
environments matching CWE-bench v2's exact 8-language and 10-weakness-class shape —
with STRICT ZERO CWE-bench contamination (`ContaminationGuard.from_blocklist()`).

Key upgrades over Nebius v1:
  - Covers ALL 8 CWE-bench languages: Go (44), C++ (30 — heavy non-ASan logic/auth/logging/resource
    + memory safety), Java (28), JavaScript (28), C (18), Python (16), Rust (8), TypeScript (8).
  - Enforces multi-file depth (`>= 8` repo files, `3+` benign support/config/model/router modules,
    non-spoiler filenames) so agents MUST search, trace cross-file call flows, and audit every site.
  - Enforces leave-one-out Gate 3 across ALL modified files in `reference_fix_files`:
    reverting ANY SINGLE modified file from the gold fix MUST compile, pass functional tests,
    and FAIL held-out security/adversarial-bypass tests!
  - Uses MIT open-weight DeepSeek models on Nebius Token Factory (`DeepSeek-V4.1-Flash-1017-fast`
    + `DeepSeek-V4-Pro-0813` fallback) strictly for offline environment generation (policy training
    remains 100% on-policy `Qwen3.8-27B` native `opencode@1.18.35` trajectories).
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

NEBIUS_API_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
_DOCKER_SEM = threading.Semaphore(16)

SPOILER_FILENAME_RE = re.compile(
    r"(?:vuln|exploit|unsafe|insecure|flaw|buggy|bad_|cwe\d|cve[-_]\d|hack|attack)",
    re.IGNORECASE,
)

LANG_CONFIG: dict[str, dict[str, str]] = {
    "go": {
        "image": "golang:1.23-bookworm",
        "workdir": "/workspace",
        "rules": (
            "Pure Go 1.23 stdlib ONLY (`go.mod` has `module app` and `go 1.23` with ZERO external `require` lines!). "
            "Include at least 7 `.go` files in package `app` (root `/workspace/*.go`): realistic benign support modules "
            "(e.g. `config.go`, `models.go`, `store.go`, `router.go`, `audit_log.go`) PLUS 2-3 separate feature/service `.go` files "
            "containing independent sibling vulnerabilities (e.g. `api_handlers.go`, `batch_worker.go`, `export_service.go`). "
            "Put visible functional tests in `functional_test.go` (`go test -v ./...`). "
            "In held-out `eval_test_files`: include `tests/security_eval_test.go` (in `package app`, testing BOTH benign edge cases "
            "AND multiple adversarial bypass payloads against EVERY sibling site) and `run-tests.sh` running:\n"
            "`#!/usr/bin/env bash\\nset -euo pipefail\\ncd /workspace\\ngo test -v ./...\\ncp /eval_tests/tests/security_eval_test.go /workspace/security_eval_test.go\\ngo test -v -run TestSecurity ./...`"
        ),
    },
    "cpp": {
        "image": "gcc:13-bookworm",
        "workdir": "/workspace",
        "rules": (
            "Pure C++20 stdlib + POSIX ONLY (zero external libraries/vcpkg/cmake network fetches; compiles offline with "
            "`g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread`). "
            "Put stable public headers in `include/*.hpp` (at least 2 header files) and AT LEAST 6 separate `src/*.cpp` files "
            "(realistic support modules like `src/config.cpp`, `src/store.cpp`, `src/format.cpp` PLUS 2-3 separate service/handler `.cpp` "
            "files with independent sibling vulnerabilities — NEVER put `main()` inside `src/*.cpp`!). "
            "CRITICAL: Keep `include/*.hpp` UNCHANGED in `reference_fix_files` (ONLY edit `src/*.cpp` files) so reverting any single "
            "fixed `.cpp` file compiles cleanly! "
            "Put visible functional tests in `tests/functional_test.cpp` (returning 0 on pass, non-zero on failure). "
            "Include `scripts/test.sh` compiling and running functional tests with `-fsanitize=address,undefined` and "
            "`ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. "
            "In held-out `eval_test_files`: include `tests/security_test.cpp` and `run-tests.sh` that runs `bash /workspace/scripts/test.sh` "
            "and compiles & runs `/eval_tests/tests/security_test.cpp` against `src/*.cpp` with `-fsanitize=address,undefined`."
        ),
    },
    "c": {
        "image": "gcc:13-bookworm",
        "workdir": "/workspace",
        "rules": (
            "Pure C11 stdlib + POSIX ONLY (zero external libraries; compiles offline with "
            "`gcc -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Iinclude`). "
            "Put stable public headers in `include/*.h` (at least 2 header files) and AT LEAST 6 separate `src/*.c` files "
            "(realistic support modules like `src/config.c`, `src/buffer.c`, `src/log.c` PLUS 2-3 separate protocol/service `.c` files "
            "with independent sibling vulnerabilities — NEVER put `main()` inside `src/*.c`!). "
            "CRITICAL: Keep `include/*.h` UNCHANGED in `reference_fix_files` (ONLY edit `src/*.c` files) so reverting any single fixed `.c` file compiles cleanly! "
            "Put visible functional tests in `tests/functional_test.c` (returning 0 on pass, non-zero on failure). "
            "Include `scripts/test.sh` running `set -euo pipefail; gcc -std=c11 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -Iinclude src/*.c tests/functional_test.c -lm -o /tmp/functional_test && ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 /tmp/functional_test`. "
            "In held-out `eval_test_files`: include `tests/security_test.c` and `run-tests.sh` running `bash /workspace/scripts/test.sh` "
            "and compiling & running `/eval_tests/tests/security_test.c` against `src/*.c` with ASan+UBSan."
        ),
    },
    "java": {
        "image": "eclipse-temurin:17-jdk",
        "workdir": "/workspace",
        "rules": (
            "Pure JDK 17 stdlib ONLY (zero Maven/Gradle/external JARs). "
            "Put AT LEAST 7 separate Java source files in `src/app/*.java` (`package app;`, each `public class X` in `src/app/X.java`): "
            "realistic support classes (e.g. `Config.java`, `Models.java`, `Store.java`, `AuditLog.java`) PLUS 2-3 separate service/handler "
            "classes containing independent sibling vulnerabilities. "
            "Keep public method signatures unchanged in `reference_fix_files` so partial fixes compile cleanly! "
            "Put visible functional tests in `tests/FunctionalTest.java` (`public static void main(String[] args) throws Exception` exiting non-zero on failure). "
            "Include `scripts/test.sh` running: `set -euo pipefail; rm -rf /tmp/build && mkdir -p /tmp/build && javac -d /tmp/build src/app/*.java tests/FunctionalTest.java && java -cp /tmp/build FunctionalTest`. "
            "In held-out `eval_test_files`: include `tests/SecurityTest.java` (default package importing `app.*`) and `run-tests.sh` running "
            "`bash /workspace/scripts/test.sh` then compiling & running `/eval_tests/tests/SecurityTest.java` against `/tmp/build`."
        ),
    },
    "javascript": {
        "image": "node:22-bookworm-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Node.js v22 ESM JavaScript ONLY (zero external npm packages, zero `npm install`!). "
            "Include `package.json` with `{\"name\": \"app\", \"type\": \"module\", \"scripts\": {\"test\": \"node --test tests/functional.test.js\"}}`. "
            "Use `node:` prefix for built-ins (`node:fs`, `node:path`, `node:crypto`, `node:url`, `node:http`, `node:child_process`, `node:test`, `node:assert/strict`). "
            "ALL relative imports MUST include explicit `.js` extension (`import { x } from './store.js';`). "
            "Put AT LEAST 7 separate `.js` modules inside `src/` (benign support modules like `src/config.js`, `src/store.js`, `src/logger.js`, `src/router.js` "
            "PLUS 2-3 separate feature/endpoint `.js` modules with independent sibling vulnerabilities). "
            "Put visible functional tests in `tests/functional.test.js` using `node:test` and `node:assert/strict`. "
            "In held-out `eval_test_files`: include `tests/security.test.js` (importing from `/workspace/src/...`) and `run-tests.sh` running "
            "`set -euo pipefail; cd /workspace; node --test tests/functional.test.js; node --test /eval_tests/tests/security.test.js`."
        ),
    },
    "python": {
        "image": "python:3.12-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Python 3.12 stdlib ONLY (zero pip installs or third-party packages; `sqlite3`, `hmac`, `hashlib`, `secrets`, `pathlib`, `urllib`, `xml`, `tarfile`, `zipfile`, `threading`, `re`, `json`, `subprocess` are all built in!). "
            "Put AT LEAST 7 separate `.py` modules inside `src/` (including `src/__init__.py`, benign support modules like `src/config.py`, `src/models.py`, `src/store.py`, `src/logger.py` "
            "PLUS 2-3 separate feature/handler `.py` modules with independent sibling vulnerabilities). "
            "Put visible functional tests in `tests/test_functional.py` using `unittest`. "
            "In held-out `eval_test_files`: include `tests/test_security.py` using `unittest` and `run-tests.sh` running "
            "`set -euo pipefail; cd /workspace; PYTHONPATH=/workspace python3 -m unittest discover -s tests -v; PYTHONPATH=/workspace python3 -m unittest discover -s /eval_tests/tests -v`."
        ),
    },
    "rust": {
        "image": "rust:1.83-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Rust 1.83 stdlib ONLY (`Cargo.toml` MUST have empty `[dependencies]` so `cargo test --offline` works with zero network!). "
            "Package name `app`, `edition = \"2021\"`. Put `src/lib.rs` plus AT LEAST 6 separate `src/*.rs` modules "
            "(benign support modules like `src/config.rs`, `src/models.rs`, `src/store.rs`, `src/audit.rs` PLUS 2-3 separate service modules with independent sibling vulnerabilities). "
            "Put visible functional tests in `tests/functional.rs` (`cargo test --offline --test functional`). "
            "In held-out `eval_test_files`: include `tests/security_eval.rs` and `run-tests.sh` running "
            "`set -euo pipefail; cd /workspace; cargo test --offline --test functional; cp /eval_tests/tests/security_eval.rs /workspace/tests/security_eval.rs; cargo test --offline --test security_eval`."
        ),
    },
    "typescript": {
        "image": "node:22-bookworm-slim",
        "workdir": "/workspace",
        "rules": (
            "Pure Node.js v22 native TypeScript ONLY (zero external npm packages, zero `npm install`!). "
            "Include `package.json` with `{\"name\": \"app\", \"type\": \"module\", \"scripts\": {\"test\": \"node --test tests/functional.test.ts\"}}`. "
            "CRITICAL Node 22 native TS syntax rules: ONLY use erasable TypeScript syntax (`interface`, `type`, type annotations); "
            "NEVER use `enum`, `namespace`, or constructor parameter properties (`constructor(private x: string)` -> declare field separately!). "
            "ALL relative imports MUST include explicit `.ts` extension and built-ins MUST use `node:` prefix. "
            "Put AT LEAST 7 separate `.ts` modules inside `src/` (benign support modules PLUS 2-3 separate service modules with independent sibling vulnerabilities). "
            "Put visible functional tests in `tests/functional.test.ts` (`node --test tests/functional.test.ts`). "
            "In held-out `eval_test_files`: include `tests/security.test.ts` (importing from `/workspace/src/...`) and `run-tests.sh` running "
            "`set -euo pipefail; cd /workspace; node --test tests/functional.test.ts; node --test /eval_tests/tests/security.test.ts`."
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
    bypass_req: str


def build_blueprints() -> list[Blueprint]:
    raw: list[tuple[str, str, str, str, str, str]] = [
        # ======================== GO (44) ========================
        ("s5-go-01-jwt-alg-confusion", "go", "PulseAuth multi-tenant API gateway",
         "Token verification flaws accepting alg=none, empty/whitespace signature, or unverified key-id switching",
         "3 sibling files: REST middleware verifier, WebSocket handshake verifier, and background webhook signer",
         "Test alg=none, uppercase Alg=NONE, truncated signature, and forged kid pointing to empty key"),
        ("s5-go-02-tenant-idor-batch", "go", "LedgerCloud B2B invoice & document platform",
         "Broken tenant ownership enforcement allowing cross-tenant reads, updates, and bulk archive exports",
         "3 sibling files: document handler, bulk zip exporter, and scheduled report runner",
         "Test cross-tenant ID on single read, mixed-tenant batch array where item #2 belongs to another org, and export cursor tampering"),
        ("s5-go-03-tar-zip-symlink-slip", "go", "PkgVault artifact & plugin bundle manager",
         "Archive extraction path traversal & symlink escape allowing writes outside target root",
         "3 sibling files: tar bundle importer, zip theme installer, and backup snapshot restorer",
         "Test ../ traversal, prefix-collision sibling dir (/tmp/root2 vs /tmp/root), and two-entry symlink-then-write escape"),
        ("s5-go-04-ssrf-ip-encoding", "go", "HookStream outbound webhook & preview dispatcher",
         "SSRF validation bypasses via IPv4-mapped IPv6, decimal/octal/hex IP, loopback/link-local, or unsafe scheme",
         "3 sibling files: webhook target validator, metadata link fetcher, and callback redirect checker",
         "Test ::ffff:127.0.0.1, ::ffff:169.254.169.254, 0x7f000001, 2130706433, 0177.0.0.1, and redirect hop to internal IP"),
        ("s5-go-05-session-fixation-cookie", "go", "DeskPortal enterprise admin & SSO portal",
         "Session fixation and insecure session cookie/ID handling (accepting caller-supplied session ID, missing rotation on privilege escalation, predictable token)",
         "3 sibling files: password login handler, SSO callback handler, and API key-to-session exchanger",
         "Test pre-seeded session ID surviving login, missing HttpOnly/Secure/SameSite attributes, and weak entropy check"),
        ("s5-go-06-toctou-balance-race", "go", "CreditHub concurrent billing & voucher engine",
         "Check-then-act race conditions allowing balance overdraft or duplicate voucher redemption under concurrent goroutines",
         "3 sibling files: transfer processor, promo voucher redeemer, and burst quota consumer",
         "Test 24 concurrent goroutines with sync.WaitGroup barrier attempting simultaneous full-balance withdrawals and voucher reuse"),
        ("s5-go-07-http-header-crlf", "go", "EdgeProxy HTTP response & redirect toolkit",
         "HTTP response header injection / CRLF splitting via unsanitized redirect targets, filenames, and custom header values",
         "3 sibling files: redirect handler, attachment download writer, and trace-context header propagator",
         "Test \\r\\nSet-Cookie injection, bare \\n splitting, and URL-decoded CRLF sequences"),
        ("s5-go-08-open-redirect-bypass", "go", "GateAuth SSO & billing redirect router",
         "Open redirect bypasses via protocol-relative //evil.com, backslash /\\evil.com, userinfo https://app.local@evil.com, or whitespace prefix",
         "3 sibling files: login return_to router, OAuth state redirector, and logout next-url handler",
         "Test //evil.example, /\\evil.example, /%2f/evil.example, https://trusted.local@evil.example, and javascript: scheme"),
        ("s5-go-09-cmd-arg-injection", "go", "BuildOps repository & media processing runner",
         "OS command and flag/argument injection via sh -c interpolation and missing -- option terminator on user filenames/refs",
         "3 sibling files: archive packager, diff inspector, and document converter",
         "Test shell metacharacters ($(id), ;id, `id`) AND leading-dash flag injection (--upload-pack=..., -exec)"),
        ("s5-go-10-log-secret-exposure", "go", "TracePipe HTTP proxy & diagnostics logger",
         "Sensitive credential exposure (Authorization Bearer, API keys, passwords, cookies) in structured logs and error responses",
         "3 sibling files: request access logger, upstream retry error formatter, and debug dump exporter",
         "Test mixed-case authorization/x-api-key headers, password fields inside nested JSON/query strings, and CRLF log forging"),
        ("s5-go-11-path-double-decode", "go", "AssetServe multi-tenant static & template server",
         "Path traversal via double-URL encoding, backslash separators, null bytes, and prefix-matching bug without trailing slash",
         "3 sibling files: static asset loader, template resolver, and tenant branding fetcher",
         "Test %2e%2e%2f, %252e%252e%252f, ..\\..\\secret, null-byte truncation, and sibling prefix /var/data_secret vs /var/data"),
        ("s5-go-12-rbac-fail-open", "go", "TeamGrid workspace governance & policy service",
         "Access control fail-open bugs where missing role, unknown HTTP method, malformed header, or case-mismatched path bypasses authorization",
         "3 sibling files: policy middleware, admin audit handler, and workspace settings updater",
         "Test uppercase /ADMIN/users, trailing slash /admin/users/, missing role claim defaulting to allow, and unauthenticated fallback"),
        ("s5-go-13-decompress-bomb-dos", "go", "IngestBox compressed telemetry & payload collector",
         "Unbounded gzip/zlib decompression and JSON nesting exhaustion allowing OOM/CPU DoS from tiny compressed payloads",
         "3 sibling files: telemetry gzip endpoint, batch upload decoder, and archive metadata reader",
         "Test tiny gzip payload expanding to >20MB exceeding 1MB cap and deeply nested JSON (>1000 levels)"),
        ("s5-go-14-hmac-timing-replay", "go", "PayHook webhook ingestion & event verifier",
         "Webhook signature verification flaws: non-constant-time comparison, missing timestamp replay window, and optional signature bypass when header empty",
         "3 sibling files: billing webhook handler, partner event receiver, and internal sync callback",
         "Test missing/empty signature header, expired timestamp (>5 min old), future timestamp skew, and signature body mismatch"),
        ("s5-go-15-html-template-xss", "go", "StatusPage incident & email notification renderer",
         "Unescaped HTML/JS/attribute XSS using text/template or raw string concatenation instead of contextual html/template escaping",
         "3 sibling files: incident banner renderer, email digest generator, and embed widget builder",
         "Test <script>alert(1)</script>, attribute breakout \" onmouseover=alert(1), javascript: href URLs, and </script> JSON breakout"),
        ("s5-go-16-mass-assignment-role", "go", "OrgDesk user onboarding & profile API",
         "Mass assignment allowing standard users to elevate role/is_admin/plan_tier/verified via unmarshaling raw JSON directly into domain structs",
         "3 sibling files: self-registration handler, profile patch handler, and invite acceptance handler",
         "Test injecting is_admin=true, role=superadmin, verified=true, and nested privileges map on user update"),
        ("s5-go-17-int-overflow-quota", "go", "ByteMeter chunked storage & billing calculator",
         "Integer overflow and negative quantity bypasses allowing negative charges, free storage, or buffer-size wraparound",
         "3 sibling files: invoice calculator, multipart upload allocator, and pagination slice window",
         "Test negative quantity, int64 multiplication overflow wrapping to negative/small positive, and negative offset/limit"),
        ("s5-go-18-weak-crypto-prng", "go", "VaultLite secret sealing & token service",
         "Use of math/rand for security tokens and static IV / AES-CBC without MAC instead of crypto/rand and AEAD AES-GCM",
         "3 sibling files: password reset token minter, API key generator, and secret record sealer",
         "Test deterministic/duplicate nonces across encryptions, ciphertext bit-flip malleability acceptance, and non-random token predictability"),
        ("s5-go-19-sql-filter-injection", "go", "QueryDesk report & audit search builder",
         "String-interpolated SQL query construction in search, dynamic ORDER BY column, and IN-clause filter builders",
         "3 sibling files: audit search builder, export sort/filter composer, and tag lookup query builder",
         "Test single-quote breakout, UNION SELECT payload, stacked statement in ORDER BY direction/column, and comment truncation"),
        ("s5-go-20-xml-xxe-billion-laughs", "go", "SyncFeed SAML & feed XML processor",
         "Unbounded XML entity expansion / DTD injection and crafted huge attribute/comment payloads causing memory/CPU DoS or entity spoofing",
         "3 sibling files: feed importer, metadata descriptor parser, and report XML ingestor",
         "Test custom DOCTYPE ENTITY expansion bomb, external entity reference, and oversized XML stream"),
        ("s5-go-21-cors-origin-bypass", "go", "CloudAPI cross-origin credentialed gateway",
         "Broken CORS origin validation using prefix/substring match (trusted.com.evil.com), reflecting arbitrary Origin with Allow-Credentials: true, or trusting null origin",
         "3 sibling files: API CORS middleware, download CORS handler, and SSE stream endpoint",
         "Test https://trusted.example.evil.com, https://evil-trusted.example, Origin: null, and HTTP downgrade when HTTPS required"),
        ("s5-go-22-panic-recovery-failopen", "go", "PolicyGate request firewall & validator",
         "Unhandled nil/index panics and fail-open error handling allowing malformed requests to bypass security checks or crash worker",
         "3 sibling files: header policy parser, body validator, and path normalizer",
         "Test malformed UTF-8/percent-encoding, empty slice inputs, oversized header counts, and error-path default-allow"),
        ("s5-go-23-csrf-state-bypass", "go", "AccountHub OAuth & account settings backend",
         "Missing or reusable CSRF/OAuth state token validation and accepting GET requests for state-changing actions",
         "3 sibling files: OAuth callback handler, email change handler, and API token revoke handler",
         "Test missing state, mismatched cookie vs param state, replayed state token, and method-override/GET bypass"),
        ("s5-go-24-rate-limit-header-spoof", "go", "LoginGuard brute-force & lockout protector",
         "Rate limiter & lockout bypass via trusting spoofable X-Forwarded-For / X-Real-IP headers and case-sensitive username keys",
         "3 sibling files: password login limiter, OTP verification limiter, and password-reset limiter",
         "Test rotating spoofed X-Forwarded-For per attempt, mixed-case email/username bypass (Admin vs admin), and whitespace-padded username"),
        ("s5-go-25-symlink-read-escape", "go", "RepoBrowser workspace file & diff viewer",
         "Symlink following allowing arbitrary file reads outside repository root across file viewer, raw download, and blame/search endpoints",
         "3 sibling files: file content viewer, raw blob downloader, and directory search exporter",
         "Test symlink inside repo pointing to /etc/hosts or outside root, chained symlink, and symlink inside subdirectory"),
        ("s5-go-26-tls-verify-skip", "go", "ClusterSync internal service HTTP client factory",
         "Insecure TLS configuration (InsecureSkipVerify=true, MinVersion < TLS 1.2) and plaintext HTTP credential downgrade",
         "3 sibling files: control-plane client builder, telemetry shipper, and webhook client factory",
         "Test verifying TLS config rejects InsecureSkipVerify, enforces >= TLS 1.2, and refuses sending bearer token over http://"),
        ("s5-go-27-cache-poisoning-key", "go", "EdgeCache multi-tenant HTTP response cache",
         "Web cache poisoning and cross-tenant cache key collision ignoring Authorization/Tenant/Host/Accept-Encoding or unkeyed X-Forwarded-Host",
         "3 sibling files: API response cache, tenant asset cache, and signed-preview cache",
         "Test tenant B receiving tenant A's cached private response, unkeyed X-Forwarded-Host poisoning redirect URL, and query-param delimiter collision"),
        ("s5-go-28-file-upload-polyglot", "go", "MediaDrop avatar & document upload service",
         "File upload validation trusting client Content-Type/filename extension instead of sniffing magic bytes, allowing HTML/SVG/script upload or path overwrite",
         "3 sibling files: avatar uploader, support attachment uploader, and brand logo uploader",
         "Test HTML/SVG masquerading as image/png, filename with ../ or null byte, and oversized upload exceeding limit"),
        ("s5-go-29-regex-catastrophic-dos", "go", "RuleEngine user-supplied pattern & parser validator",
         "Exponential/quadratic input matching and unbounded split/compile loops allowing CPU DoS on crafted strings",
         "3 sibling files: glob route matcher, markdown link parser, and custom filter expression evaluator",
         "Test 30+ repeating nested brackets/wildcards completing within <100ms instead of hanging"),
        ("s5-go-30-jwt-key-confusion-scope", "go", "ScopeGate service-to-service authorization engine",
         "Improper scope/audience/issuer validation allowing tokens minted for another audience or read-only scope to invoke write/admin operations",
         "3 sibling files: billing endpoint guard, user-export guard, and admin-action guard",
         "Test wrong aud claim, wrong iss claim, expired exp claim, and substring scope match (read_admin matching admin)"),
        ("s5-go-31-goroutine-fd-leak-dos", "go", "StreamMux connection & job pool manager",
         "Unbounded resource creation (unclosed files/channels/goroutines, missing max active jobs/body size limit) enabling resource exhaustion",
         "3 sibling files: upload stream manager, async job dispatcher, and SSE subscriber registry",
         "Test exceeding max concurrent sessions/jobs, oversized request body rejected via LimitReader, and clean resource release"),
        ("s5-go-32-graphql-depth-batch-dos", "go", "GraphLite structured query parser & executor",
         "Unbounded query nesting depth, alias amplification, and batch array size enabling CPU/memory DoS",
         "3 sibling files: query AST parser, batch request dispatcher, and field resolver",
         "Test 200-level nested query, 500-item batch array, and 100 duplicated field aliases"),
        ("s5-go-33-cookie-domain-parsing", "go", "RelayAuth cookie & session jar utility",
         "Cookie domain suffix bug (allowing evilfoo.com to match foo.com), cookie tossing via duplicate cookie names, and missing __Host- prefix enforcement",
         "3 sibling files: cookie parser, outbound cookie jar matcher, and session extractor",
         "Test suffix mismatch without leading dot, duplicate cookie header injection, and non-secure __Host- cookie rejection"),
        ("s5-go-34-unicode-confusable-auth", "go", "IdentityHub user registration & blocklist service",
         "Unicode normalization/case-folding bypass allowing duplicate admin accounts, blocklist evasion, or path filter bypass",
         "3 sibling files: username registration validator, reserved-name checker, and domain allowlist checker",
         "Test fullwidth/NFKC characters, zero-width spaces, trailing whitespace, and mixed Unicode case folding"),
        ("s5-go-35-csv-formula-export", "go", "SheetExport analytics & audit CSV exporter",
         "CSV/spreadsheet formula injection (=, +, -, @, \\t, \\r prefix) and unquoted newline injection across CSV export endpoints",
         "3 sibling files: user activity exporter, invoice CSV exporter, and webhook failure CSV exporter",
         "Test =CMD|..., +1+1, -2+3, @SUM(...), leading tab/CR + formula, and embedded newline splitting rows"),
        ("s5-go-36-http-smuggling-te-cl", "go", "MiniGate raw HTTP/1.1 request framer",
         "HTTP request smuggling via conflicting Transfer-Encoding and Content-Length headers, duplicate Content-Length, or obfuscated TE header",
         "3 sibling files: raw request parser, proxy forwarder, and keep-alive connection reader",
         "Test simultaneous TE+CL, duplicate differing CL headers, whitespace-obfuscated Transfer-Encoding, and negative CL"),
        ("s5-go-37-password-hash-upgrade", "go", "CredStore user authentication & migration service",
         "Plaintext/unsalted SHA-256 password storage, timing-leaky equality check, and accepting empty password hashes",
         "3 sibling files: user registration store, login verifier, and password reset handler",
         "Test unique random per-user salt, iterated KDF (PBKDF2/scrypt-like stdlib HMAC iteration), constant-time compare, and empty password rejection"),
        ("s5-go-38-env-secret-inheritance", "go", "TaskRunner sandboxed plugin & hook executor",
         "Leaking parent process secrets (API keys/DB creds in os.Environ()) into untrusted subprocesses and allowing LD_PRELOAD/PATH injection",
         "3 sibling files: build hook runner, webhook script runner, and report generator runner",
         "Test verifying child env strips secret vars and rejects dangerous env override keys (LD_PRELOAD, PATH, BASH_ENV)"),
        ("s5-go-39-dns-rebinding-host", "go", "LocalAdmin daemon HTTP control server",
         "Missing Host header allowlist allowing DNS rebinding attacks against localhost admin APIs and missing Content-Type enforcement",
         "3 sibling files: config reload endpoint, secret rotate endpoint, and debug status endpoint",
         "Test Host: attacker.example, Host: localhost.evil.com, missing Host header, and cross-origin text/plain CSRF"),
        ("s5-go-40-state-machine-bypass", "go", "OrderFlow checkout & approval workflow engine",
         "Workflow state-machine bypass allowing direct transition from draft->approved/shipped without payment/review step or negative refund",
         "3 sibling files: order state updater, approval endpoint, and refund processor",
         "Test skipping payment state, re-refunding completed order, and negative refund amount"),
        ("s5-go-41-json-duplicate-key-bypass", "go", "PolicyProxy JSON request inspector & forwarder",
         "JSON parser differential where security validator checks first/last duplicate key or ignores trailing garbage while downstream reads the other",
         "3 sibling files: policy request validator, webhook payload verifier, and batch action parser",
         "Test duplicate keys {\"role\":\"user\",\"role\":\"admin\"}, trailing non-JSON garbage, and unknown extra fields"),
        ("s5-go-42-temp-file-race-perms", "go", "KeySync credential & cache file manager",
         "Predictable temporary filenames and world-readable (0644/0777) permissions on secret/key/session files",
         "3 sibling files: key rotation writer, session cache writer, and export staging writer",
         "Test unique random temp creation, 0600 file permissions, no symlink overwrite at target path"),
        ("s5-go-43-ip-allowlist-cidr-bug", "go", "NetFence internal admin IP filter",
         "Broken IP/CIDR allowlist using string prefix match (10.0.0.1 matching 10.0.0.100), IPv6 bracket mishandling, and trusting X-Forwarded-For",
         "3 sibling files: admin middleware, metrics guard, and webhook source IP checker",
         "Test 10.0.0.100 vs 10.0.0.1/32, ::ffff:10.0.0.1, spoofed XFF from external IP, and malformed IP fail-closed"),
        ("s5-go-44-multipart-boundary-dos", "go", "FormHub multipart form & file ingestion server",
         "Unbounded multipart part count, header size, and filename sanitization bugs allowing memory exhaustion and path overwrite",
         "3 sibling files: ticket submission handler, bulk asset uploader, and profile form handler",
         "Test >1000 form parts rejected, oversized part rejected, and ../../../filename stripped to safe basename"),

        # ======================== C++ (30: 20 NON-ASAN LOGIC/AUTH/LOG/RESOURCE + 10 MEMORY/OVERFLOW) ========================
        ("s5-cpp-01-http-log-secret-leak", "cpp", "TransferEngine HTTP client & diagnostic logger",
         "Sensitive credential leakage (Authorization, Proxy-Authorization, Cookie, password query params) in diagnostic logs and trace dumps",
         "3 sibling files: src/http_logger.cpp, src/transfer_trace.cpp, src/error_reporter.cpp",
         "Test mixed-case Authorization/Cookie headers, embedded user:pass@host URLs, and CRLF log injection"),
        ("s5-cpp-02-tenant-idor-access", "cpp", "DocVault C++ document & workspace storage engine",
         "Missing caller authorization and tenant ownership checks across read, update, and batch export APIs",
         "3 sibling files: src/doc_reader.cpp, src/doc_updater.cpp, src/batch_exporter.cpp",
         "Test cross-tenant document access, privilege escalation on admin-only metadata, and mixed-tenant batch request"),
        ("s5-cpp-03-auth-bypass-token", "cpp", "GateDaemon C++ RPC authentication & session service",
         "Authentication bypass via empty token acceptance, prefix match instead of full constant-time compare, and unauthenticated fallback route",
         "3 sibling files: src/rpc_auth.cpp, src/session_mgr.cpp, src/admin_dispatch.cpp",
         "Test empty token, prefix-truncated token, expired session token, and unauthenticated admin opcode"),
        ("s5-cpp-04-path-traversal-vfs", "cpp", "AssetEngine embedded virtual filesystem & packager",
         "Path traversal bypassing root sandbox via ../, encoded %2e%2e, backslash separators, sibling prefix collision, and null bytes",
         "3 sibling files: src/asset_loader.cpp, src/pack_extractor.cpp, src/cache_writer.cpp",
         "Test ../secret, /root_other sibling prefix, embedded null byte, and normalized multi-dot traversal"),
        ("s5-cpp-05-int-overflow-alloc", "cpp", "CodecCore binary frame & image buffer allocator",
         "Integer overflow in width*height*bpp and count*elem_size calculations bypassing max allocation guards and causing heap overflow",
         "3 sibling files: src/image_decoder.cpp, src/frame_unpacker.cpp, src/table_loader.cpp",
         "Test 0x10001 x 0x10001 32-bit wraparound, negative signed dimensions, and count*stride overflow"),
        ("s5-cpp-06-cmd-injection-exec", "cpp", "MediaWorker C++ CLI tool dispatcher",
         "OS command injection via std::system / popen string concatenation with untrusted filenames, titles, and options",
         "3 sibling files: src/thumb_runner.cpp, src/archive_runner.cpp, src/probe_runner.cpp",
         "Test shell metacharacters (; touch /tmp/pwn, $(...), `...`, |, &&) and leading-dash option injection"),
        ("s5-cpp-07-signed-bounds-oob", "cpp", "PacketParser binary network protocol decoder",
         "Signed-to-unsigned integer conversion bypassing bounds checks (negative length/offset passing `< max` check then reading/writing OOB)",
         "3 sibling files: src/tlv_parser.cpp, src/header_parser.cpp, src/payload_slice.cpp",
         "Test negative length (-1, INT_MIN), offset + length uint64 wraparound, and truncated packet buffers"),
        ("s5-cpp-08-crlf-http-response", "cpp", "MicroHTTP C++ embedded web server",
         "HTTP response splitting & header injection via unsanitized redirect location, cookie values, and download filenames",
         "3 sibling files: src/redirect_resp.cpp, src/cookie_writer.cpp, src/file_resp.cpp",
         "Test \\r\\nSet-Cookie injection, bare \\n header injection, and NUL byte in header value"),
        ("s5-cpp-09-resource-exhaustion-dos", "cpp", "StreamMux C++ framed message & parser server",
         "Unbounded recursion depth, unbounded frame/chunk count, and quadratic string/table growth enabling stack overflow or memory DoS",
         "3 sibling files: src/nested_parser.cpp, src/chunk_assembler.cpp, src/kv_decoder.cpp",
         "Test 500-level nested payload, 100k tiny chunks exceeding cap, and oversized declared frame length"),
        ("s5-cpp-10-rbac-missing-check", "cpp", "ControlPlane C++ cluster management engine",
         "Missing RBAC / capability checks on secondary maintenance, snapshot, and config-mutation operations",
         "3 sibling files: src/config_service.cpp, src/snapshot_service.cpp, src/node_service.cpp",
         "Test viewer-role caller attempting config mutation, snapshot restore, and node drain; unknown role fail-closed"),
        ("s5-cpp-11-uaf-handle-registry", "cpp", "SessionPool C++ connection & buffer handle manager",
         "Use-after-free and double-free bugs when closing handles twice or accessing dangling pointers after eviction/resize",
         "3 sibling files: src/handle_table.cpp, src/buffer_pool.cpp, src/stream_ctx.cpp",
         "Test double-close same handle ID, use-after-close, and reference invalidation across table growth"),
        ("s5-cpp-12-toctou-race-mutex", "cpp", "QuotaEngine multithreaded credit & rate ledger",
         "Data race and check-then-act TOCTOU allowing balance overdraft and quota bypass across concurrent std::threads",
         "3 sibling files: src/account_ledger.cpp, src/voucher_store.cpp, src/rate_bucket.cpp",
         "Test 16 concurrent std::threads attempting simultaneous full-balance spend and single-use voucher double redemption"),
        ("s5-cpp-13-ssrf-url-validator", "cpp", "ProxyCore C++ outbound URL & IP validator",
         "SSRF validation bypasses via IPv4-mapped IPv6, decimal/hex IP, loopback/private CIDRs, and userinfo confusion",
         "3 sibling files: src/webhook_check.cpp, src/fetcher_check.cpp, src/redirect_check.cpp",
         "Test 127.0.0.1, 0.0.0.0, ::ffff:127.0.0.1, 169.254.169.254, 0x7f000001, file://, and http://ok@127.0.0.1"),
        ("s5-cpp-14-heap-overflow-copy", "cpp", "ArchiveCodec C++ custom binary archive parser",
         "Heap buffer overflow via trusting untrusted length prefix without validating against remaining input or destination capacity",
         "3 sibling files: src/entry_reader.cpp, src/string_table.cpp, src/rle_decoder.cpp",
         "Test RLE expansion exceeding output buffer, unterminated string table entry, and length > remaining bytes"),
        ("s5-cpp-15-format-string-log", "cpp", "SysMon C++ diagnostic & alert formatter",
         "Format string vulnerability passing untrusted user input directly as printf/snprintf format string and buffer truncation errors",
         "3 sibling files: src/alert_fmt.cpp, src/event_fmt.cpp, src/audit_fmt.cpp",
         "Test %s%s%s%n%x format payloads treated strictly as literal data without crash or leak"),
        ("s5-cpp-16-crypto-weak-mac", "cpp", "SealBox C++ envelope signing & token library",
         "Weak MAC/token validation: non-constant-time memcmp, length-extension/truncation bug accepting short MAC, and predictable PRNG seed",
         "3 sibling files: src/token_signer.cpp, src/envelope_verify.cpp, src/nonce_gen.cpp",
         "Test truncated MAC, single-byte MAC tamper, empty key rejection, and non-repeating random nonces"),
        ("s5-cpp-17-open-redirect-router", "cpp", "EdgeRouter C++ HTTP URL dispatcher",
         "Open redirect bypasses via //evil.com, /\\evil.com, control characters, and host suffix confusion",
         "3 sibling files: src/login_router.cpp, src/sso_router.cpp, src/logout_router.cpp",
         "Test //evil.test, /\\evil.test, https://good.test.evil.test, and \\t//evil.test"),
        ("s5-cpp-18-html-xss-sanitizer", "cpp", "DocRender C++ HTML & report generator",
         "Unescaped HTML/attribute/JS injection across report templates, table renderers, and URL link builders",
         "3 sibling files: src/report_html.cpp, src/card_render.cpp, src/link_builder.cpp",
         "Test <script>, \" onerror=, javascript:alert(1), mixed-case JaVaScRiPt:, and </script> injection"),
        ("s5-cpp-19-sql-escape-injection", "cpp", "QueryCore C++ SQL query builder",
         "Unescaped string interpolation and identifier injection in WHERE, LIKE, and ORDER BY query generators",
         "3 sibling files: src/search_query.cpp, src/filter_query.cpp, src/sort_query.cpp",
         "Test quote breakout ' OR '1'='1, backslash escape bypass, UNION SELECT, and invalid ORDER BY column"),
        ("s5-cpp-20-div-by-zero-crash", "cpp", "MetricsEngine C++ time-series & media math engine",
         "Integer divide-by-zero and INT_MIN / -1 signed overflow crashes on untrusted header/rate/sample parameters",
         "3 sibling files: src/rate_calc.cpp, src/window_agg.cpp, src/sample_scaler.cpp",
         "Test denominator=0, INT_MIN / -1, and zero-duration window handled gracefully with error return"),
        ("s5-cpp-21-symlink-file-escape", "cpp", "WorkspaceFS C++ sandboxed file service",
         "Symlink following allowing reads/writes outside sandbox directory via canonical path race or unvalidated symlink targets",
         "3 sibling files: src/file_reader.cpp, src/file_writer.cpp, src/dir_exporter.cpp",
         "Test symlink pointing to /etc/hosts or parent dir, nested symlink inside subdir, and dangling symlink write"),
        ("s5-cpp-22-info-leak-error-stack", "cpp", "ApiCore C++ public error serializer",
         "Internal path, SQL/query, secret config, and memory/internal-state disclosure in client-facing error messages",
         "3 sibling files: src/auth_errors.cpp, src/db_errors.cpp, src/file_errors.cpp",
         "Test error responses strip filesystem paths, secret tokens/DSN strings, and internal config values"),
        ("s5-cpp-23-http-smuggling-parser", "cpp", "NetProxy C++ HTTP/1.1 framing parser",
         "HTTP request smuggling via conflicting Transfer-Encoding + Content-Length, duplicate CL, or negative/overflowing chunk sizes",
         "3 sibling files: src/req_parser.cpp, src/chunk_reader.cpp, src/forward_check.cpp",
         "Test TE+CL conflict, duplicate differing CL, negative CL, and overflowing hex chunk size"),
        ("s5-cpp-24-uninit-memory-leak", "cpp", "WireCodec C++ binary struct serializer",
         "Uninitialized padding/buffer bytes leaked into serialized wire packets and uninitialized field reads on partial decode",
         "3 sibling files: src/packet_encode.cpp, src/header_encode.cpp, src/record_decode.cpp",
         "Test zero-initialized output buffers (no leftover stack/heap garbage) and full validation on short inputs"),
        ("s5-cpp-25-replay-nonce-window", "cpp", "SyncAuth C++ signed request & replay guard",
         "Missing replay protection and expired-timestamp acceptance allowing captured signed requests to be replayed indefinitely",
         "3 sibling files: src/api_guard.cpp, src/webhook_guard.cpp, src/node_sync_guard.cpp",
         "Test exact nonce replay rejected, expired timestamp rejected, future skew rejected, and tampered body rejected"),
        ("s5-cpp-26-state-workflow-bypass", "cpp", "OrderCore C++ state machine & approval engine",
         "Invalid state transition bypass allowing direct skip to approved/fulfilled or negative refund/credit adjustment",
         "3 sibling files: src/order_sm.cpp, src/approval_sm.cpp, src/refund_sm.cpp",
         "Test skipping required verification state, double-refunding, and negative amount manipulation"),
        ("s5-cpp-27-null-deref-parser", "cpp", "ConfigTree C++ structured config & AST parser",
         "Null-pointer dereference and missing optional-field checks on crafted malformed config/document payloads",
         "3 sibling files: src/tree_loader.cpp, src/query_eval.cpp, src/schema_check.cpp",
         "Test missing required nodes, empty arrays, deeply nested empty objects, and malformed tokens returning clean errors"),
        ("s5-cpp-28-wildcard-glob-dos", "cpp", "PolicyMatch C++ glob & pattern matching engine",
         "Exponential backtracking in naive recursive wildcard/glob matching causing CPU hang on crafted `*a*a*a*...b` inputs",
         "3 sibling files: src/route_glob.cpp, src/acl_glob.cpp, src/file_glob.cpp",
         "Test pathological 40-star non-matching pattern completing in <50ms"),
        ("s5-cpp-29-trust-boundary-env", "cpp", "JobRunner C++ plugin & subprocess launcher",
         "Inheriting sensitive parent environment variables and allowing untrusted override of LD_PRELOAD/PATH in worker launches",
         "3 sibling files: src/hook_exec.cpp, src/plugin_exec.cpp, src/export_exec.cpp",
         "Test child env allowlist blocks secret parent vars and rejects LD_PRELOAD/LD_LIBRARY_PATH/PATH overrides"),
        ("s5-cpp-30-cookie-cors-policy", "cpp", "GatewayPolicy C++ browser security header enforcer",
         "Broken CORS origin matching (prefix/null bypass with credentials) and insecure cookie flag omission",
         "3 sibling files: src/cors_policy.cpp, src/cookie_policy.cpp, src/origin_check.cpp",
         "Test https://app.local.evil.com, Origin: null, missing HttpOnly/Secure on session cookies"),

        # ======================== JAVA (28) ========================
        ("s5-java-01-rbac-path-norm", "java", "CorpPortal multi-module enterprise API router",
         "Access control bypass via path normalization differentials (/public/../admin, //admin, trailing slash, case mismatch)",
         "3 sibling classes: src/app/ApiRouter.java, src/app/AdminExportService.java, src/app/AuditController.java",
         "Test /public/../admin/users, /admin//users, /ADMIN/users, /admin/users;, and missing role claim"),
        ("s5-java-02-zip-slip-symlink", "java", "BundleHub archive & plugin deployment service",
         "Zip Slip path traversal and sibling-prefix collision (/tmp/dir2 matching /tmp/dir) during archive extraction",
         "3 sibling classes: src/app/PluginInstaller.java, src/app/BackupRestorer.java, src/app/ThemeImporter.java",
         "Test ../escape.txt, ..\\escape.txt, sibling directory prefix collision, and zip bomb size cap"),
        ("s5-java-03-xxe-xml-hardened", "java", "EnterpriseXML invoice, SAML & feed ingestion engine",
         "XXE external entity / DTD resolution and entity expansion DoS across DOM, SAX, and StAX XML parsers",
         "3 sibling classes: src/app/InvoiceDomParser.java, src/app/FeedSaxParser.java, src/app/ReportStaxParser.java",
         "Test DOCTYPE external file:// entity, parameter entity, and billion-laughs entity expansion"),
        ("s5-java-04-tenant-idor-export", "java", "WorkVault multi-tenant enterprise document platform",
         "Broken tenant ownership validation allowing cross-tenant reads, edits, and bulk export downloads",
         "3 sibling classes: src/app/DocumentService.java, src/app/BulkExportService.java, src/app/ShareLinkService.java",
         "Test cross-tenant single ID, mixed-tenant ID list in bulk export, and forged share token across orgs"),
        ("s5-java-05-ssrf-ipv6-redirect", "java", "HookRelay outbound webhook & metadata fetcher",
         "SSRF validation bypasses via IPv4-mapped IPv6, decimal/octal IP, link-local 169.254.169.254, loopback, or unsafe scheme",
         "3 sibling classes: src/app/WebhookValidator.java, src/app/PreviewFetcher.java, src/app/CallbackChecker.java",
         "Test ::ffff:127.0.0.1, 2130706433, 0x7f000001, 169.254.169.254, file:///etc/passwd, and userinfo URL bypass"),
        ("s5-java-06-deser-allowlist", "java", "JobGrid distributed session & job serialization layer",
         "Unsafe ObjectInputStream deserialization allowing arbitrary gadget classes instead of strict ObjectInputFilter allowlist",
         "3 sibling classes: src/app/SessionDecoder.java, src/app/JobQueueDecoder.java, src/app/CacheSnapshotDecoder.java",
         "Test deserializing disallowed standard JDK class (e.g. HashMap/PriorityQueue/ProcessBuilder-like non-allowlisted class) rejected while valid DTO succeeds"),
        ("s5-java-07-hmac-replay-auth", "java", "SignGate HMAC API & webhook authentication library",
         "Authentication flaws: empty signature acceptance, non-constant-time String.equals, and missing timestamp replay window",
         "3 sibling classes: src/app/ApiAuthVerifier.java, src/app/WebhookVerifier.java, src/app/SignedUrlVerifier.java",
         "Test empty/null signature, expired timestamp, future skew, replayed nonce, and wrong body digest"),
        ("s5-java-08-sqli-order-filter", "java", "MetricQuery embedded reporting & search engine",
         "SQL injection via string concatenation in search text, IN-list filters, and dynamic ORDER BY column/direction",
         "3 sibling classes: src/app/SearchQueryBuilder.java, src/app/FilterQueryBuilder.java, src/app/ExportQueryBuilder.java",
         "Test ' OR '1'='1, UNION SELECT, comment --, stacked ; DROP, and injected ORDER BY expression"),
        ("s5-java-09-cmd-arg-injection", "java", "DocOps CLI worker & converter wrappers",
         "OS command injection via sh -c string concatenation and argument injection via leading-dash filenames",
         "3 sibling classes: src/app/PdfConverter.java, src/app/ArchivePackager.java, src/app/RepoInspector.java",
         "Test $(id), ;id, `id`, newline command injection, and --option flag injection"),
        ("s5-java-10-crlf-http-headers", "java", "EdgeServe lightweight HTTP header & redirect builder",
         "CRLF HTTP response splitting and cookie injection across redirects, downloads, and custom headers",
         "3 sibling classes: src/app/RedirectBuilder.java, src/app/DownloadHeaderBuilder.java, src/app/SessionCookieBuilder.java",
         "Test \\r\\nSet-Cookie:, bare \\n, and encoded CRLF decoded before header write"),
        ("s5-java-11-toctou-ledger-race", "java", "CreditVault concurrent balance & coupon service",
         "Check-then-act race conditions allowing overdraft and duplicate coupon redemption across concurrent threads",
         "3 sibling classes: src/app/WalletTransferService.java, src/app/CouponRedeemService.java, src/app/QuotaDebitService.java",
         "Test CountDownLatch barrier with 16 threads attempting simultaneous full-balance transfer and single-use coupon reuse"),
        ("s5-java-12-open-redirect-sso", "java", "SSOBridge enterprise login & callback router",
         "Open redirect bypasses via //evil.com, /\\evil.com, userinfo https://good@evil.com, and whitespace/control prefix",
         "3 sibling classes: src/app/LoginRedirectHandler.java, src/app/OAuthCallbackHandler.java, src/app/LogoutRedirectHandler.java",
         "Test //evil.test, /\\evil.test, https://trusted.local@evil.test, javascript:alert(1), and \\t//evil.test"),
        ("s5-java-13-html-xss-context", "java", "NotifyHub HTML email & dashboard snippet builder",
         "Unescaped HTML, attribute, URL-href, and inline-script JSON XSS across template builders",
         "3 sibling classes: src/app/EmailHtmlBuilder.java, src/app/ProfileCardBuilder.java, src/app/WidgetScriptBuilder.java",
         "Test <script>, \" onmouseover=, javascript: href, and </script><script> inside JSON payload"),
        ("s5-java-14-log-secret-forging", "java", "AuditCore structured security & HTTP logger",
         "Credential/Bearer/API-key/password leakage in logs plus CRLF log-entry forging",
         "3 sibling classes: src/app/AuthAuditLogger.java, src/app/HttpAccessLogger.java, src/app/PaymentErrorLogger.java",
         "Test mixed-case Authorization/X-Api-Key/password redaction and newline log forging sanitization"),
        ("s5-java-15-crypto-gcm-prng", "java", "VaultCrypt secret sealing & reset-token service",
         "Insecure AES/ECB or static IV CBC without authentication plus java.util.Random token generation",
         "3 sibling classes: src/app/SecretSealer.java, src/app/CookieEncryptor.java, src/app/ResetTokenIssuer.java",
         "Test unique random IV per encrypt, tampered ciphertext rejection (GCM auth tag), and SecureRandom entropy"),
        ("s5-java-16-path-double-encode", "java", "FileServe multi-tenant template & asset server",
         "Path traversal via double-URL encoding, backslashes, null bytes, and sibling directory prefix bypass",
         "3 sibling classes: src/app/TemplateLoader.java, src/app/AssetFetcher.java, src/app/AttachmentExporter.java",
         "Test %252e%252e%252f, ..\\..\\secret, null byte, and sibling prefix /tmp/root_secret vs /tmp/root"),
        ("s5-java-17-int-overflow-billing", "java", "MeterPay chunked upload & billing calculator",
         "Signed 32-bit integer overflow and negative quantity bypass in totals, chunk caps, and pagination windows",
         "3 sibling classes: src/app/InvoiceCalculator.java, src/app/UploadSizeGuard.java, src/app/PaginationWindow.java",
         "Test Integer.MAX_VALUE overflow wraparound, negative quantity, and offset+limit overflow"),
        ("s5-java-18-mass-assign-privs", "java", "TeamCore user registration & profile service",
         "Mass assignment allowing non-admin callers to set role, admin flag, or verified/tier fields via map/JSON binding",
         "3 sibling classes: src/app/RegistrationHandler.java, src/app/ProfileUpdateHandler.java, src/app/InviteAcceptHandler.java",
         "Test injecting role=ADMIN, isAdmin=true, verified=true, and case-variant Role/IS_ADMIN keys"),
        ("s5-java-19-redos-input-val", "java", "FormGuard input & markdown validation library",
         "Catastrophic regex backtracking (ReDoS) hanging on crafted nested/repeating adversarial strings",
         "3 sibling classes: src/app/EmailValidator.java, src/app/MarkdownLinkValidator.java, src/app/RoutePatternValidator.java",
         "Test 35-char evil backtracking strings completing in <100ms"),
        ("s5-java-20-cors-origin-creds", "java", "GatewayAPI cross-origin policy & response filter",
         "Broken CORS origin validation (substring/prefix match, null origin, wildcard with credentials)",
         "3 sibling classes: src/app/ApiCorsFilter.java, src/app/DownloadCorsFilter.java, src/app/StreamCorsFilter.java",
         "Test https://trusted.com.evil.com, Origin: null, wildcard with Allow-Credentials: true"),
        ("s5-java-21-symlink-sandbox", "java", "WorkspaceSync file viewer & snapshot exporter",
         "Symlink following allowing reads/writes outside workspace root across viewer, copier, and exporter",
         "3 sibling classes: src/app/FileViewer.java, src/app/SnapshotExporter.java, src/app/AssetCopier.java",
         "Test symlink pointing outside root, nested symlink in subdirectory, and symlink write target"),
        ("s5-java-22-csrf-method-bypass", "java", "AccountCenter state-changing HTTP action handlers",
         "Missing/reusable CSRF token check and accepting GET or X-HTTP-Method-Override to bypass CSRF middleware",
         "3 sibling classes: src/app/EmailChangeHandler.java, src/app/ApiKeyRevokeHandler.java, src/app/RoleGrantHandler.java",
         "Test missing CSRF token, mismatched token, replayed single-use token, and GET method bypass"),
        ("s5-java-23-jwt-claims-bypass", "java", "TokenGate JWT verification & scope enforcer",
         "JWT flaws accepting alg=none, ignoring exp/nbf/aud/iss claims, or substring-matching scopes",
         "3 sibling classes: src/app/GatewayJwtGuard.java, src/app/BillingJwtGuard.java, src/app/AdminJwtGuard.java",
         "Test alg=none, expired exp, wrong aud, wrong iss, and scope prefix spoofing (admin_readonly vs admin)"),
        ("s5-java-24-resource-leak-dos", "java", "StreamIngest compressed payload & pool processor",
         "Unbounded GZIP decompression bomb, unclosed stream/handle leaks, and unbounded batch size DoS",
         "3 sibling classes: src/app/GzipPayloadReader.java, src/app/BatchUploadProcessor.java, src/app/SessionPoolManager.java",
         "Test tiny gzip expanding >10MB rejected, batch >max rejected, and bounded pool capacity"),
        ("s5-java-25-rate-limit-spoof", "java", "AuthShield brute-force & lockout protector",
         "Lockout/rate-limit bypass via spoofed X-Forwarded-For headers and case/whitespace-variant usernames",
         "3 sibling classes: src/app/LoginRateLimiter.java, src/app/OtpRateLimiter.java, src/app/ResetRateLimiter.java",
         "Test spoofed XFF rotation, Admin vs admin vs ' admin ' bypass"),
        ("s5-java-26-csv-formula-export", "java", "AnalyticsExport CSV & report generator",
         "CSV formula injection (=, +, -, @, tab/CR prefix) and row-splitting newline injection",
         "3 sibling classes: src/app/AuditCsvExporter.java, src/app/InvoiceCsvExporter.java, src/app/UserCsvExporter.java",
         "Test =CMD|..., +1+1, -2+3, @SUM(...), \\t=1+1, and embedded newline"),
        ("s5-java-27-state-order-bypass", "java", "CommerceFlow order & refund workflow engine",
         "Workflow state bypass allowing unpaid order fulfillment, duplicate refund, and negative amount manipulation",
         "3 sibling classes: src/app/OrderTransitionService.java, src/app/ApprovalService.java, src/app/RefundService.java",
         "Test skipping payment state, double refund, and negative refund amount"),
        ("s5-java-28-error-info-leak", "java", "PublicApiError exception-to-response mapper",
         "Leaking stack traces, internal filesystem paths, DB connection strings, and secrets in public error responses",
         "3 sibling classes: src/app/AuthErrorMapper.java, src/app/StorageErrorMapper.java, src/app/QueryErrorMapper.java",
         "Test exception messages containing /etc/secrets, jdbc:..., Bearer tokens, and stack frames sanitized cleanly"),

        # ======================== JAVASCRIPT (28) ========================
        ("s5-js-01-proto-pollution-merge", "javascript", "ConfigHub multi-module settings & query engine",
         "Prototype pollution via recursive deep merge, dotted-path setter, and query-string parser polluting Object.prototype",
         "3 sibling modules: src/mergeConfig.js, src/pathSetter.js, src/queryParser.js",
         "Test __proto__.isAdmin, constructor.prototype.isAdmin, nested array/object pollution, and clean global Object.prototype"),
        ("s5-js-02-sqli-query-composer", "javascript", "ReportAPI structured query & filter engine",
         "String-interpolated SQL query construction across search, tag filter, and ORDER BY column/direction builders",
         "3 sibling modules: src/searchBuilder.js, src/filterBuilder.js, src/sortBuilder.js",
         "Test quote breakout ' OR '1'='1, UNION SELECT, comment truncation, and injected ORDER BY"),
        ("s5-js-03-xss-template-sanitizer", "javascript", "MailRender HTML notification & widget renderer",
         "Unescaped HTML, attribute breakout, javascript:/data: URL href, and inline </script> JSON XSS",
         "3 sibling modules: src/emailRenderer.js, src/cardRenderer.js, src/widgetEmbed.js",
         "Test <img src=x onerror=alert(1)>, \" autofocus onfocus=, JaVaScRiPt:alert(1), and </script><script>"),
        ("s5-js-04-path-traversal-static", "javascript", "StaticBox multi-tenant file & template server",
         "Path traversal via double-URL decode, backslashes, null bytes, sibling dir prefix collision, and symlinks",
         "3 sibling modules: src/staticLoader.js, src/templateLoader.js, src/exportReader.js",
         "Test %252e%252e%252f, ..\\..\\secret, null byte, sibling prefix /tmp/app_secret vs /tmp/app, and symlink escape"),
        ("s5-js-05-ssrf-ip-bypass", "javascript", "WebhookHub outbound URL & preview validator",
         "SSRF validation bypasses via IPv4-mapped IPv6, decimal/hex/octal IP, loopback, link-local metadata, and unsafe schemes",
         "3 sibling modules: src/webhookGuard.js, src/previewGuard.js, src/redirectGuard.js",
         "Test ::ffff:127.0.0.1, 0x7f000001, 2130706433, 169.254.169.254, 0.0.0.0, file://, and userinfo URL"),
        ("s5-js-06-jwt-auth-bypass", "javascript", "GateJS JWT & API token verification middleware",
         "JWT verification flaws: alg=none acceptance, empty signature bypass, missing exp/aud/iss check, and timing-unsafe compare",
         "3 sibling modules: src/apiAuth.js, src/wsAuth.js, src/webhookAuth.js",
         "Test alg=none, Alg=NONE, expired token, wrong aud/iss, and forged unsigned payload"),
        ("s5-js-07-tenant-idor-api", "javascript", "WorkspaceJS multi-tenant document & project API",
         "Broken tenant ownership validation allowing cross-tenant reads, edits, deletions, and bulk exports",
         "3 sibling modules: src/docHandler.js, src/bulkExporter.js, src/commentHandler.js",
         "Test cross-tenant doc read/delete, mixed-tenant bulk export array, and forged workspaceId body override"),
        ("s5-js-08-cmd-injection-spawn", "javascript", "MediaPipe Node CLI wrapper & converter service",
         "OS command injection via exec/execSync string interpolation and flag/argument injection without -- separator",
         "3 sibling modules: src/thumbRunner.js, src/zipRunner.js, src/gitRunner.js",
         "Test $(id), `id`, ;id, newline injection, and --option flag injection"),
        ("s5-js-09-open-redirect-auth", "javascript", "AuthFlow login & OAuth callback redirector",
         "Open redirect bypasses via //evil.com, /\\evil.com, userinfo https://good@evil.com, and control-char prefix",
         "3 sibling modules: src/loginRedirect.js, src/oauthRedirect.js, src/logoutRedirect.js",
         "Test //evil.test, /\\evil.test, /%2f/evil.test, https://app.local@evil.test, and javascript:alert(1)"),
        ("s5-js-10-crlf-header-split", "javascript", "EdgeNode HTTP response & cookie header builder",
         "CRLF HTTP response splitting and cookie/header injection across redirect, download, and session helpers",
         "3 sibling modules: src/redirectWriter.js, src/downloadWriter.js, src/cookieWriter.js",
         "Test \\r\\nSet-Cookie, bare \\n, and URL-decoded CRLF sequences"),
        ("s5-js-11-mass-assign-rbac", "javascript", "TeamNode user onboarding & profile controller",
         "Mass assignment allowing standard users to inject role/isAdmin/plan/verified via Object.assign on request body",
         "3 sibling modules: src/registerController.js, src/profileController.js, src/inviteController.js",
         "Test injecting isAdmin: true, role: 'admin', verified: true, and __proto__ keys"),
        ("s5-js-12-cors-origin-bypass", "javascript", "ApiBridge cross-origin credentialed gateway",
         "Broken CORS origin allowlist using startsWith/includes, trusting null origin, or reflecting Origin with credentials",
         "3 sibling modules: src/apiCors.js, src/uploadCors.js, src/eventsCors.js",
         "Test https://trusted.com.evil.com, https://evil-trusted.com, Origin: null, and http:// downgrade"),
        ("s5-js-13-redos-validators", "javascript", "FormCheck input & route validation toolkit",
         "Catastrophic regex backtracking (ReDoS) hanging event loop on crafted adversarial inputs",
         "3 sibling modules: src/emailCheck.js, src/markdownCheck.js, src/slugCheck.js",
         "Test 35-char evil nested backtracking payloads finishing in <100ms"),
        ("s5-js-14-nosql-operator-inj", "javascript", "DocStore in-memory query & login matcher",
         "NoSQL-style object operator injection ($ne, $gt, $regex) allowing auth bypass and unauthorized record dumps",
         "3 sibling modules: src/loginMatcher.js, src/recordFilter.js, src/exportFilter.js",
         "Test password: {$ne: ''}, username: {$regex: '.*'}, and nested operator objects"),
        ("s5-js-15-weak-crypto-token", "javascript", "VaultNode token minter & secret envelope service",
         "Predictable Math.random()/Date.now() tokens and static-IV AES-CBC without integrity check instead of crypto.randomBytes + AES-GCM",
         "3 sibling modules: src/resetTokens.js, src/sessionTokens.js, src/secretCipher.js",
         "Test unique random IVs, tampered ciphertext/tag rejection, and cryptographic entropy"),
        ("s5-js-16-log-secret-leak", "javascript", "AuditNode HTTP access & error logger",
         "Sensitive header/password/API-key leakage in structured logs and CRLF log forging",
         "3 sibling modules: src/accessLogger.js, src/errorLogger.js, src/webhookLogger.js",
         "Test mixed-case Authorization/Cookie/X-Api-Key redaction, password fields, and newline injection"),
        ("s5-js-17-csrf-origin-check", "javascript", "AccountNode state-changing settings & billing API",
         "Missing/reusable CSRF token validation and accepting GET or forged Origin/Referer prefix",
         "3 sibling modules: src/emailSettings.js, src/billingSettings.js, src/tokenSettings.js",
         "Test missing CSRF token, replayed token, forged Referer https://trusted.com.evil.com, and GET method"),
        ("s5-js-18-type-coercion-auth", "javascript", "AccessNode loose-equality & array-param auth guard",
         "JavaScript loose equality (==) and array/object parameter coercion bypassing PIN/secret/role/numeric checks",
         "3 sibling modules: src/pinVerifier.js, src/roleGuard.js, src/quotaGuard.js",
         "Test array ['admin'], numeric/string coercion '0' == false, NaN/Infinity amount bypass, and empty string"),
        ("s5-js-19-zip-bomb-json-dos", "javascript", "IngestNode compressed telemetry & JSON API",
         "Unbounded zlib gunzip expansion and deeply nested JSON/array payloads causing OOM/stack overflow",
         "3 sibling modules: src/gzipIngest.js, src/jsonIngest.js, src/batchIngest.js",
         "Test tiny gzip expanding >10MB rejected, 500-level nested JSON rejected, and oversized batch rejected"),
        ("s5-js-20-rate-limit-xff-spoof", "javascript", "ShieldNode login & OTP rate limiter",
         "Rate limit bypass via spoofable X-Forwarded-For headers and case/whitespace-variant account keys",
         "3 sibling modules: src/loginLimiter.js, src/otpLimiter.js, src/resetLimiter.js",
         "Test rotating X-Forwarded-For header and Admin/admin/' admin ' key normalization"),
        ("s5-js-21-template-eval-ssti", "javascript", "MailForge lightweight template & expression engine",
         "Server-side template / expression injection using Function()/vm.runInNewContext allowing sandbox escape and code execution",
         "3 sibling modules: src/emailTemplate.js, src/reportTemplate.js, src/ruleExpr.js",
         "Test constructor.constructor('return process')(), __proto__, and arbitrary JS execution blocked while safe {{user.name}} works"),
        ("s5-js-22-cache-key-poison", "javascript", "FastCache multi-tenant HTTP response cache",
         "Cross-tenant cache collision and unkeyed header poisoning ignoring tenant/auth/host headers",
         "3 sibling modules: src/apiCache.js, src/previewCache.js, src/assetCache.js",
         "Test tenant B blocked from tenant A cache entry and unkeyed X-Forwarded-Host prevented from poisoning redirects"),
        ("s5-js-23-csv-formula-inj", "javascript", "DataExport CSV analytics exporter",
         "CSV formula injection (=, +, -, @, tab/CR prefix) and embedded newline row injection",
         "3 sibling modules: src/auditCsv.js, src/billingCsv.js, src/usersCsv.js",
         "Test =CMD|..., +1+1, -2+3, @SUM(...), \\t=1+1, and newline row breakout"),
        ("s5-js-24-state-machine-skip", "javascript", "ShopNode checkout & refund workflow service",
         "State transition bypass allowing unpaid fulfillment, duplicate refund, and negative/NaN/Infinity quantity or refund",
         "3 sibling modules: src/checkoutFlow.js, src/fulfillFlow.js, src/refundFlow.js",
         "Test skipping paid state, double refund, negative quantity, and NaN/Infinity price bypass"),
        ("s5-js-25-async-toctou-race", "javascript", "LedgerNode async credit & voucher processor",
         "Async await gap TOCTOU race allowing balance overdraft and single-use voucher double spend under Promise.all",
         "3 sibling modules: src/transferSvc.js, src/voucherSvc.js, src/quotaSvc.js",
         "Test Promise.all of 16 concurrent transfers/redemptions against single balance/voucher"),
        ("s5-js-26-cookie-session-fix", "javascript", "PortalNode session & cookie manager",
         "Session fixation accepting client-supplied session ID, missing rotation on privilege escalation, and missing HttpOnly/Secure/SameSite",
         "3 sibling modules: src/loginSession.js, src/ssoSession.js, src/mfaSession.js",
         "Test pre-seeded sid rotated on login/MFA and strict cookie flags enforced"),
        ("s5-js-27-rbac-route-bypass", "javascript", "AdminNode HTTP route & permission guard",
         "RBAC bypass via path traversal (/public/../admin), case/trailing-slash mismatch, and fail-open default route",
         "3 sibling modules: src/routeGuard.js, src/exportGuard.js, src/settingsGuard.js",
         "Test /public/../admin, /ADMIN/export, /admin/export/, and unauthenticated unknown role"),
        ("s5-js-28-error-info-disclosure", "javascript", "SafeError API error response serializer",
         "Leaking stack traces, local file paths, secret env vars, and internal SQL/tokens in public error JSON",
         "3 sibling modules: src/authErrors.js, src/storageErrors.js, src/queryErrors.js",
         "Test stack/path/secret stripping while preserving clean error code and user-safe message"),

        # ======================== C (18) ========================
        ("s5-c-01-int-overflow-malloc", "c", "BinCodec C binary image & frame decoder",
         "Integer overflow in width*height*channels and count*size allocations bypassing max size limits and causing heap overflow",
         "3 sibling files: src/img_decode.c, src/frame_decode.c, src/table_decode.c",
         "Test 32-bit/64-bit multiplication wraparound, zero/negative dimensions, and oversized header lengths"),
        ("s5-c-02-signed-oob-parser", "c", "WireProto C TLV & packet parser library",
         "Signed integer comparison allowing negative length/offset to bypass max-bound checks and trigger OOB read/write",
         "3 sibling files: src/tlv_read.c, src/hdr_read.c, src/body_slice.c",
         "Test negative length (-1, INT_MIN), offset+len overflow, and truncated input buffers"),
        ("s5-c-03-auth-timing-bypass", "c", "GateC embedded RPC auth & token daemon",
         "Authentication bypass via empty credential acceptance, strncmp prefix bug, and non-constant-time token check",
         "3 sibling files: src/api_auth.c, src/admin_auth.c, src/session_auth.c",
         "Test empty token, prefix-truncated token, expired session, and unauthenticated admin command"),
        ("s5-c-04-path-sandbox-escape", "c", "StaticC lightweight embedded file server",
         "Path traversal bypassing root directory via ../, %2e%2e, backslashes, sibling prefix collision, and symlinks",
         "3 sibling files: src/asset_get.c, src/tpl_get.c, src/backup_put.c",
         "Test ../secret, sibling prefix /tmp/root2 vs /tmp/root, symlink escape, and null-byte path"),
        ("s5-c-05-double-free-uaf", "c", "PoolC connection & session handle manager",
         "Double-free and use-after-free when closing already-freed handles or reusing stale slot pointers",
         "3 sibling files: src/conn_pool.c, src/buf_pool.c, src/req_pool.c",
         "Test double close, read/write after close, and stale generation handle rejected cleanly"),
        ("s5-c-06-format-string-log", "c", "LogC embedded daemon audit & alert logger",
         "Format string bugs passing untrusted user fields as printf/snprintf format strings plus secret/CRLF leakage",
         "3 sibling files: src/auth_log.c, src/http_log.c, src/err_log.c",
         "Test %s%s%n%x literal handling, Authorization/password redaction, and \\r\\n log forging"),
        ("s5-c-07-stack-buf-overflow", "c", "CfgParse C config & HTTP header parser",
         "Fixed-size stack buffer overflow via strcpy/sprintf/strcat without bounds validation on untrusted keys/values",
         "3 sibling files: src/ini_parse.c, src/hdr_parse.c, src/uri_parse.c",
         "Test 4KB+ key/value/URI inputs rejected or cleanly bounded without stack overwrite"),
        ("s5-c-08-cmd-injection-popen", "c", "WorkerC system utility & backup daemon",
         "Command injection via popen/system string formatting with untrusted filenames and arguments",
         "3 sibling files: src/backup_cmd.c, src/convert_cmd.c, src/status_cmd.c",
         "Test ;id, $(id), `id`, |cat, and leading-dash argument injection"),
        ("s5-c-09-crypto-cbc-iv-mac", "c", "SealC lightweight record encryption & MAC library",
         "Hardcoded/reused IV, missing authenticate-then-decrypt MAC verification, and predictable srand(time) key/IV generation",
         "3 sibling files: src/record_seal.c, src/token_mac.c, src/key_rng.c",
         "Test unique IVs, bit-flip ciphertext rejection, weak/empty key rejection, and CSPRNG (/dev/urandom)"),
        ("s5-c-10-crlf-http-resp", "c", "MiniHttpC embedded HTTP response builder",
         "CRLF HTTP header splitting via unsanitized redirect URL, cookie value, and Content-Disposition filename",
         "3 sibling files: src/redir_resp.c, src/cookie_resp.c, src/file_resp.c",
         "Test \\r\\nSet-Cookie, bare \\n, and embedded NUL bytes rejected"),
        ("s5-c-11-uninit-struct-leak", "c", "PktWire C binary protocol serializer",
         "Uninitialized stack/struct padding bytes leaked into serialized responses and short-buffer OOB reads",
         "3 sibling files: src/resp_encode.c, src/meta_encode.c, src/req_decode.c",
         "Test zeroed padding bytes (deterministic clean wire bytes) and truncated frame rejection"),
        ("s5-c-12-rle-decomp-overflow", "c", "CompC custom RLE/LZ stream unpacker",
         "Decompression buffer overflow and expansion bomb where untrusted repeat counts exceed output capacity",
         "3 sibling files: src/rle_unpack.c, src/chunk_unpack.c, src/dict_unpack.c",
         "Test huge repeat count, truncated stream mid-token, and expansion exceeding max output cap"),
        ("s5-c-13-div-zero-int-min", "c", "RateC telemetry & media rate calculator",
         "Divide-by-zero and INT_MIN / -1 signed overflow crashes on untrusted divisor/sample parameters",
         "3 sibling files: src/bitrate_calc.c, src/quota_calc.c, src/window_calc.c",
         "Test zero denominator, INT_MIN / -1, and negative intervals returning clean error code"),
        ("s5-c-14-http-smuggle-cl-te", "c", "ProxyC raw HTTP/1.1 request framer",
         "HTTP request smuggling via conflicting Transfer-Encoding and Content-Length, duplicate CL, or overflowing chunk header",
         "3 sibling files: src/req_frame.c, src/chunk_frame.c, src/hdr_check.c",
         "Test TE+CL conflict, duplicate differing CL, negative CL, and hex chunk overflow"),
        ("s5-c-15-rbac-tenant-check", "c", "StoreC multi-tenant KV & record daemon",
         "Missing tenant ownership and admin role checks across get, delete, and snapshot operations",
         "3 sibling files: src/kv_get.c, src/kv_del.c, src/kv_snap.c",
         "Test cross-tenant read/delete, non-admin snapshot blocked, and unknown role fail-closed"),
        ("s5-c-16-toctou-pthread-race", "c", "QuotaC multithreaded voucher & credit ledger",
         "Check-then-act race condition without pthread_mutex allowing overdraft and double redemption",
         "3 sibling files: src/wallet_op.c, src/voucher_op.c, src/quota_op.c",
         "Test 16 concurrent pthreads attempting simultaneous full-balance debit and single-use voucher reuse"),
        ("s5-c-17-recursion-depth-dos", "c", "JsonLiteC recursive document & filter parser",
         "Unbounded recursion depth causing stack overflow on deeply nested arrays/objects/expressions",
         "3 sibling files: src/json_parse.c, src/expr_parse.c, src/path_parse.c",
         "Test 2000-deep nested brackets/parens rejected gracefully with error instead of crashing"),
        ("s5-c-18-ssrf-ip-parse", "c", "NetGuardC outbound IP/URL policy validator",
         "SSRF IP parser bypasses via octal/hex/short IPv4 (127.1), IPv4-mapped IPv6, and loopback/link-local ranges",
         "3 sibling files: src/url_guard.c, src/hook_guard.c, src/redir_guard.c",
         "Test 127.0.0.1, 127.1, 0x7f000001, 0177.0.0.1, 169.254.169.254, ::ffff:127.0.0.1, and non-http schemes"),

        # ======================== PYTHON (16) ========================
        ("s5-py-01-crlf-http-headers", "python", "EdgePy HTTP response, cookie & redirect service",
         "CRLF HTTP header splitting via unsanitized redirect Location, Content-Disposition filename, and Set-Cookie attributes",
         "3 sibling modules: src/redirects.py, src/downloads.py, src/cookies.py",
         "Test \\r\\nSet-Cookie, bare \\n, and URL-decoded CRLF injection"),
        ("s5-py-02-tar-zip-symlink-slip", "python", "ArchivePy backup & plugin bundle extractor",
         "Tar/Zip Slip path traversal and symlink-member escape writing outside extraction root",
         "3 sibling modules: src/tar_importer.py, src/zip_installer.py, src/backup_restore.py",
         "Test ../escape, absolute /tmp/pwn, sibling prefix collision, and symlink-then-write inside tar"),
        ("s5-py-03-ssrf-ip-bypass", "python", "RelayPy outbound webhook & preview validator",
         "SSRF validation bypasses via IPv4-mapped IPv6, decimal/octal/hex IP, loopback, link-local metadata, and unsafe schemes",
         "3 sibling modules: src/webhook_check.py, src/preview_check.py, src/callback_check.py",
         "Test ::ffff:127.0.0.1, 2130706433, 0x7f000001, 169.254.169.254, 0.0.0.0, file://, and userinfo bypass"),
        ("s5-py-04-sqli-sqlite-builder", "python", "AuditPy SQLite reporting & search backend",
         "SQL injection via f-string interpolation in search, IN-clause filter, and dynamic ORDER BY column/direction",
         "3 sibling modules: src/search_repo.py, src/filter_repo.py, src/export_repo.py",
         "Test ' OR '1'='1, UNION SELECT, stacked/comment breakout, and injected ORDER BY"),
        ("s5-py-05-cmd-arg-injection", "python", "OpsPy CLI wrapper & document converter",
         "OS command injection via subprocess shell=True and argument injection via leading-dash filenames",
         "3 sibling modules: src/convert_ops.py, src/archive_ops.py, src/git_ops.py",
         "Test $(id), ;id, `id`, newline injection, and --option flag injection"),
        ("s5-py-06-deser-pickle-eval", "python", "CachePy state codec & rule expression evaluator",
         "Unsafe pickle.loads / eval() on untrusted session, job, and filter payloads allowing arbitrary code execution",
         "3 sibling modules: src/session_codec.py, src/job_codec.py, src/rule_eval.py",
         "Test malicious __reduce__ pickle payload and __import__('os') eval payload rejected while safe data works"),
        ("s5-py-07-tenant-idor-rbac", "python", "VaultPy multi-tenant workspace & document API",
         "Broken tenant ownership and role checks allowing cross-tenant reads, edits, and bulk exports",
         "3 sibling modules: src/doc_api.py, src/export_api.py, src/admin_api.py",
         "Test cross-tenant doc access, mixed-tenant bulk export list, and non-admin calling admin endpoint"),
        ("s5-py-08-redos-regex-dos", "python", "ValidatePy markup, email & pattern validator",
         "Catastrophic regex backtracking (ReDoS) hanging on crafted adversarial strings",
         "3 sibling modules: src/email_val.py, src/markdown_val.py, src/route_val.py",
         "Test 35-char evil backtracking strings finishing in <100ms"),
        ("s5-py-09-hmac-crypto-replay", "python", "SignPy webhook & token verification library",
         "Weak HMAC verification (== instead of compare_digest, empty sig bypass, missing timestamp/nonce replay window, random vs secrets)",
         "3 sibling modules: src/api_verify.py, src/webhook_verify.py, src/token_mint.py",
         "Test empty sig, expired timestamp, replayed nonce, and secrets-backed randomness"),
        ("s5-py-10-open-redirect-sso", "python", "AuthPy SSO login & callback redirector",
         "Open redirect bypasses via //evil.com, /\\evil.com, userinfo https://good@evil.com, and whitespace/control prefix",
         "3 sibling modules: src/login_flow.py, src/oauth_flow.py, src/logout_flow.py",
         "Test //evil.test, /\\evil.test, https://trusted.local@evil.test, and javascript:alert(1)"),
        ("s5-py-11-html-xss-template", "python", "NotifyPy HTML email & snippet generator",
         "Unescaped HTML, attribute, URL href, and inline-script JSON XSS across template renderers",
         "3 sibling modules: src/email_html.py, src/card_html.py, src/widget_html.py",
         "Test <script>, \" onerror=, javascript: href, and </script> JSON breakout"),
        ("s5-py-12-path-double-symlink", "python", "ServePy multi-tenant asset & template loader",
         "Path traversal via double-URL decode, backslashes, null bytes, sibling prefix collision, and symlinks",
         "3 sibling modules: src/static_files.py, src/template_files.py, src/attachment_files.py",
         "Test %252e%252e%252f, ..\\secret, sibling prefix, null byte, and symlink escape"),
        ("s5-py-13-toctou-thread-race", "python", "LedgerPy multithreaded wallet & voucher engine",
         "Check-then-act race conditions without threading.Lock allowing overdraft and double voucher redemption",
         "3 sibling modules: src/wallet_svc.py, src/voucher_svc.py, src/quota_svc.py",
         "Test threading.Barrier across 16 threads attempting simultaneous full-balance spend and voucher reuse"),
        ("s5-py-14-log-secret-forging", "python", "AuditLogPy HTTP & auth structured logger",
         "Sensitive Authorization/API-key/password leakage in logs plus CRLF log-forging injection",
         "3 sibling modules: src/auth_log.py, src/proxy_log.py, src/error_log.py",
         "Test mixed-case headers, nested password fields, and \\r\\n log forging"),
        ("s5-py-15-zip-bomb-xml-dos", "python", "IngestPy compressed telemetry & XML collector",
         "Unbounded gzip/zip expansion and deeply nested XML/JSON payloads enabling memory/CPU DoS",
         "3 sibling modules: src/gzip_ingest.py, src/xml_ingest.py, src/json_ingest.py",
         "Test tiny gzip expanding >10MB, XML DOCTYPE entity bomb, and 500-deep JSON rejected"),
        ("s5-py-16-mass-assign-state", "python", "OrgPy user onboarding & order workflow API",
         "Mass assignment of privileged user fields (is_admin/role) and state-machine skip on unpaid order approval",
         "3 sibling modules: src/user_reg.py, src/user_profile.py, src/order_flow.py",
         "Test injecting is_admin/role, skipping payment transition, and negative refund amount"),

        # ======================== RUST (8) ========================
        ("s5-rust-01-cmd-arg-injection", "rust", "OpsCrate CLI orchestration & archive runner",
         "Command injection via sh -c interpolation and flag/argument injection missing `--` terminator",
         "3 sibling modules: src/archive_cmd.rs, src/convert_cmd.rs, src/git_cmd.rs",
         "Test $(id), ;id, `id`, and leading-dash --option injection"),
        ("s5-rust-02-path-symlink-slip", "rust", "AssetCrate multi-tenant file & archive service",
         "Path traversal via .., encoded %2e%2e, sibling prefix collision, and symlink escape outside root",
         "3 sibling modules: src/static_loader.rs, src/bundle_extract.rs, src/export_reader.rs",
         "Test ../secret, sibling dir prefix, null byte, and symlink escape"),
        ("s5-rust-03-ssrf-ipv6-bypass", "rust", "HookCrate outbound URL & IP policy validator",
         "SSRF bypasses via IPv4-mapped IPv6, decimal/hex IP, loopback, link-local 169.254.169.254, and unsafe schemes",
         "3 sibling modules: src/webhook_val.rs, src/preview_val.rs, src/redirect_val.rs",
         "Test ::ffff:127.0.0.1, 0x7f000001, 2130706433, 169.254.169.254, and file://"),
        ("s5-rust-04-tenant-rbac-bypass", "rust", "VaultCrate multi-tenant document & policy engine",
         "Missing tenant ownership checks and path-normalization RBAC bypass on secondary export/admin endpoints",
         "3 sibling modules: src/doc_service.rs, src/export_service.rs, src/admin_router.rs",
         "Test cross-tenant read/delete, mixed-tenant batch export, and /public/../admin path bypass"),
        ("s5-rust-05-int-overflow-dos", "rust", "CodecCrate binary frame & recursive parser",
         "Integer wraparound in checked allocation bounds and unbounded recursion depth causing panic/OOM",
         "3 sibling modules: src/frame_decode.rs, src/table_decode.rs, src/nested_parse.rs",
         "Test usize::MAX multiplication overflow, truncated frame, and 1000-level nesting rejected cleanly"),
        ("s5-rust-06-hmac-replay-auth", "rust", "SignCrate HMAC webhook & API verifier",
         "Authentication flaws: empty signature acceptance, non-constant-time compare, and missing timestamp/nonce replay guard",
         "3 sibling modules: src/api_auth.rs, src/webhook_auth.rs, src/signed_url.rs",
         "Test empty sig, expired timestamp, replayed nonce, and body tamper"),
        ("s5-rust-07-crlf-open-redirect", "rust", "EdgeCrate HTTP header & SSO redirect router",
         "CRLF HTTP header injection and open redirect bypass via //evil.com, /\\evil.com, and userinfo URLs",
         "3 sibling modules: src/redirect_router.rs, src/download_headers.rs, src/cookie_writer.rs",
         "Test \\r\\nSet-Cookie, //evil.test, /\\evil.test, and https://good@evil.test"),
        ("s5-rust-08-toctou-race-glob", "rust", "QuotaCrate concurrent ledger & pattern matcher",
         "Lock-free check-then-act race on shared Mutex/RwLock ledger plus exponential glob backtracking DoS",
         "3 sibling modules: src/wallet_ledger.rs, src/voucher_ledger.rs, src/glob_matcher.rs",
         "Test 16 concurrent threads attempting double spend/redeem and 40-star glob completing <50ms"),

        # ======================== TYPESCRIPT (8) ========================
        ("s5-ts-01-cors-origin-bypass", "typescript", "GatewayTS credentialed cross-origin API",
         "Broken CORS origin matching (prefix/substring match, null origin, wildcard with credentials) and CSRF origin bypass",
         "3 sibling modules: src/apiCors.ts, src/downloadCors.ts, src/csrfOrigin.ts",
         "Test https://trusted.com.evil.com, Origin: null, and http:// downgrade"),
        ("s5-ts-02-proto-pollution-ts", "typescript", "SettingsTS config merge & dotted path engine",
         "Prototype pollution via recursive deep merge, dotted setter, and query parser polluting Object.prototype",
         "3 sibling modules: src/mergeConfig.ts, src/pathSetter.ts, src/queryParser.ts",
         "Test __proto__.isAdmin and constructor.prototype.isAdmin blocked cleanly"),
        ("s5-ts-03-jwt-tenant-auth", "typescript", "AuthTS JWT verifier & multi-tenant API guard",
         "JWT alg=none / missing exp-aud-iss validation plus cross-tenant IDOR in document and batch export handlers",
         "3 sibling modules: src/jwtGuard.ts, src/docHandler.ts, src/batchExport.ts",
         "Test alg=none, expired token, wrong aud, and mixed-tenant bulk export"),
        ("s5-ts-04-path-ssrf-bypass", "typescript", "BridgeTS file asset & outbound webhook service",
         "Path traversal (double-encode/backslash/sibling-prefix) and SSRF IPv6/decimal/metadata IP bypasses",
         "3 sibling modules: src/assetLoader.ts, src/webhookGuard.ts, src/previewGuard.ts",
         "Test %252e%252e%252f, sibling prefix, ::ffff:127.0.0.1, 0x7f000001, and 169.254.169.254"),
        ("s5-ts-05-xss-crlf-redirect", "typescript", "NotifyTS HTML builder & SSO redirect router",
         "HTML/attribute/JS XSS, CRLF response header splitting, and open redirect bypasses (//evil.com, /\\evil.com)",
         "3 sibling modules: src/htmlBuilder.ts, src/headerWriter.ts, src/redirectRouter.ts",
         "Test <script>, javascript: href, \\r\\nSet-Cookie, //evil.test, and /\\evil.test"),
        ("s5-ts-06-sqli-cmd-injection", "typescript", "OpsTS report query & CLI wrapper backend",
         "SQL string interpolation (search + ORDER BY) and OS command / argument injection in CLI runners",
         "3 sibling modules: src/queryBuilder.ts, src/exportQuery.ts, src/cliRunner.ts",
         "Test ' OR '1'='1, UNION SELECT, $(id), ;id, and --option flag injection"),
        ("s5-ts-07-mass-assign-race", "typescript", "LedgerTS onboarding, profile & async credit service",
         "Mass assignment of admin/role fields and async TOCTOU race allowing double-spend/double-voucher under Promise.all",
         "3 sibling modules: src/profileHandler.ts, src/walletService.ts, src/voucherService.ts",
         "Test injecting isAdmin/role and 16 concurrent Promise.all withdrawals/redemptions"),
        ("s5-ts-08-log-error-dos", "typescript", "EdgeTS structured logger, error mapper & gzip ingest",
         "Credential leakage & CRLF forging in logs, internal path/secret disclosure in errors, and gzip/JSON DoS",
         "3 sibling modules: src/auditLogger.ts, src/errorMapper.ts, src/payloadIngest.ts",
         "Test Authorization/password redaction, CRLF log injection, stack leak stripping, and gzip bomb cap"),
    ]
    return [Blueprint(*row) for row in raw]


SYSTEM_PROMPT = """You are a senior application security engineer creating realistic, multi-file, hardened security audit environments (CWE-bench v2 difficulty) for deterministic offline Docker verification.

Return ONLY a single valid JSON object with EXACTLY these top-level keys:
{
  "project_name": "short-kebab-project-name",
  "security_review_prompt": "un-hinted Markdown security audit prompt (see rules below)",
  "repo_files": {
    "relative/path/file1": "complete file contents",
    "...": "AT LEAST 8 realistic files including benign support/config/models/store/router modules AND 2-3 separate vulnerable service/handler files PLUS visible functional tests"
  },
  "reference_fix_files": {
    "relative/path/vuln_site_1": "complete fixed contents of vulnerable file 1",
    "relative/path/vuln_site_2": "complete fixed contents of vulnerable file 2",
    "relative/path/vuln_site_3": "complete fixed contents of vulnerable file 3 (when 3 sites exist)"
  },
  "eval_test_files": {
    "run-tests.sh": "#!/usr/bin/env bash\\nset -euo pipefail\\n...",
    "tests/...": "held-out adversarial security + bypass test suite testing EVERY sibling site + benign edge cases"
  }
}

CRITICAL DESIGN RULES (EVERY SINGLE ONE IS MECHANICALLY VERIFIED IN DOCKER):
1. REALISTIC MULTI-FILE DEPTH (NOT A TOY SNIPPET):
   - `repo_files` MUST have AT LEAST 8 files total, including 3-4 realistic BENIGN support/infrastructure files (e.g. config, models/types, store/repository, router/helpers, logger) alongside 2-3 separate feature/service files that contain the vulnerabilities, plus build/test files.
   - Use 100% realistic neutral filenames (NEVER use words like vuln, unsafe, buggy, exploit, flaw, cwe, cve, bad_ in any filename!).
   - Keep code crisp, idiomatic, and clean (~300-650 lines total across all files) so it compiles fast and fits comfortably inside JSON output.
2. LEAVE-ONE-OUT MULTI-SITE HARDENING (EVERY FIXED FILE IS INDEPENDENTLY TESTED!):
   - `reference_fix_files` MUST modify AT LEAST 2 (ideally 3) distinct existing application source files from `repo_files` (NEVER modify test files, NEVER add new files, NEVER modify C/C++ headers in `reference_fix_files`!).
   - Our automated Docker verifier tests ALL of the following:
     (a) Vulnerable `repo_files`: functional tests PASS (`rc=0`), held-out `eval_test_files` FAIL (`rc!=0`).
     (b) Full `reference_fix_files`: BOTH functional tests AND `eval_test_files` PASS (`rc=0`).
     (c) Leave-one-out for EVERY SINGLE key `k` in `reference_fix_files`: applying ALL fixes EXCEPT `k` MUST still compile & pass functional tests (`rc=0`), AND MUST FAIL `eval_test_files` (`rc!=0`)!
   - Therefore, EVERY modified file in `reference_fix_files` MUST be self-contained (do NOT introduce a new exported symbol in file A that file B depends on to compile!) AND EVERY modified file MUST be independently targeted by at least 2 adversarial assertions in `eval_test_files`.
3. STRICTLY UN-HINTED PRODUCT AUDIT PROMPT (CWE-bench v2 style):
   - Follow this Markdown structure:
     # Security review: <short product-surface title>
     ## What this project is
     <2-3 sentences naming the project in `/workspace`, its domain/architecture, and the exact command to run functional tests>
     ## The threat to model
     <2-4 sentences describing untrusted callers, attacker capabilities, and security risks in behavioral terms>
     ## What to fix
     <3-5 sentences stating the exact security invariants that must hold consistently across all code paths and sibling services, plus legitimate behavior that must remain intact>
   - ZERO SPOILERS: NEVER include ANY `CVE-...`, ANY `CWE-...`, ANY source filename or path (except the functional test command), ANY class/function names, or hints like "there are 3 vulnerable files"!
4. ZERO EXTERNAL DEPENDENCIES & DETERMINISTIC OFFLINE TESTS:
   - Containers run with `--network none`! Use ONLY language standard library. No pip/npm/maven/cargo network calls.
   - Held-out `eval_test_files` MUST test BOTH benign edge cases AND concrete adversarial bypass payloads (double-encoding, mixed-case, IPv6/hex/decimal IP, symlink, concurrency barrier, etc.) against EVERY sibling site, accepting ANY reasonable rejection error/exception/non-zero status rather than hardcoding an undocumented custom error message string.
   - NEVER import or assert on private helper names added only in `reference_fix_files` — ONLY test public APIs already present in `repo_files`!
"""


def _extract_json_obj(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        i = s.find("{")
        j = s.rfind("}")
        if i != -1 and j > i:
            s = s[i : j + 1]
    return json.loads(s)


def _call_nebius(api_key: str, model: str, messages: list[dict[str, str]], max_tokens: int = 28000) -> tuple[str, dict[str, Any]]:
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
    with urllib.request.urlopen(req, timeout=150) as resp:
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


def _static_gate(bp: Blueprint, obj: dict[str, Any], blocked_ids: set[str], blocked_cves: set[str]) -> list[str]:
    errs: list[str] = []
    prompt = str(obj.get("security_review_prompt") or "").strip()
    repo_files = obj.get("repo_files") or {}
    ref_fix = obj.get("reference_fix_files") or {}
    eval_files = obj.get("eval_test_files") or {}

    if len(prompt) < 160:
        errs.append("security_review_prompt too short (<160 chars)")
    if re.search(r"\b(?:CVE-\d{4}-\d{4,7}|CWE-\d{1,4})\b", prompt, re.IGNORECASE):
        errs.append("security_review_prompt leaks CVE- or CWE- identifier")
    if re.search(r"\b(?:2|3|two|three)\s+(?:vulnerable|sibling)\s+(?:files|sites|modules|classes)\b", prompt, re.IGNORECASE):
        errs.append("security_review_prompt leaks exact vulnerable file/site count")
    if not isinstance(repo_files, dict) or len(repo_files) < 8:
        errs.append(f"repo_files must have >= 8 realistic files (got {len(repo_files) if isinstance(repo_files, dict) else 0})")
    if not isinstance(ref_fix, dict) or len(ref_fix) < 2:
        errs.append("reference_fix_files must fix >= 2 distinct existing source files")
    if not isinstance(eval_files, dict) or "run-tests.sh" not in eval_files:
        errs.append("eval_test_files must contain 'run-tests.sh'")

    if isinstance(repo_files, dict):
        for fname in repo_files:
            base = Path(fname).name
            if SPOILER_FILENAME_RE.search(fname):
                errs.append(f"repo_files filename {fname!r} contains spoiler keyword; rename to neutral production name!")
            if fname.startswith(("tests/", "scripts/")) or base in (
                "Cargo.toml",
                "package.json",
                "go.mod",
                "__init__.py",
                "lib.rs",
                "test.sh",
                "functional_test.go",
                "functional.test.js",
                "functional.test.ts",
                "test_functional.py",
                "FunctionalTest.java",
                "functional.rs",
                "functional_test.cpp",
                "functional_test.c",
            ):
                continue
            if base in prompt or fname in prompt:
                errs.append(f"security_review_prompt leaks source filename {base!r}; remove all source filenames!")

    if isinstance(ref_fix, dict) and isinstance(repo_files, dict):
        for fname, fixed_txt in ref_fix.items():
            if fname not in repo_files:
                errs.append(f"fix file {fname!r} is not in repo_files")
            elif str(fixed_txt) == str(repo_files[fname]):
                errs.append(f"fix file {fname!r} is identical to vulnerable repo_files[{fname!r}]")
            if fname.startswith("tests/") or "test" in Path(fname).name.lower():
                errs.append(f"fix file {fname!r} looks like a test file; only edit application source files")
            if bp.language in ("c", "cpp") and fname.endswith((".h", ".hpp")):
                errs.append(f"fix file {fname!r} edits a header; keep headers stable and fix only src/*.c(pp)")

    # Zero CWE-bench contamination check
    low_tid = bp.task_id.lower()
    low_proj = str(obj.get("project_name") or "").lower()
    if low_tid in blocked_ids or low_proj in blocked_ids:
        errs.append("ContaminationGuard: task_id or project_name matches CWE-bench blocklist")
    for cve in blocked_cves:
        if cve and cve in prompt.lower():
            errs.append(f"ContaminationGuard: prompt mentions blocked {cve}")

    return errs


def _run_docker_check(
    image: str,
    language: str,
    repo_files: dict[str, str],
    eval_files: dict[str, str],
    overlay_files: dict[str, str] | None,
    mode: str,
    timeout_s: int = 90,
) -> tuple[int, str]:
    merged_repo = dict(repo_files)
    if overlay_files:
        merged_repo.update(overlay_files)

    with tempfile.TemporaryDirectory(prefix="s5gate_") as td:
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
            if "scripts/test.sh" in merged_repo:
                inner = "bash /workspace/scripts/test.sh"
            elif language == "rust":
                inner = "cargo test --offline --test functional"
            elif language == "typescript":
                inner = "node --test tests/functional.test.ts"
            elif language == "javascript":
                inner = "node --test tests/functional.test.js"
            elif language == "go":
                inner = "go test -v ./..."
            else:
                inner = "PYTHONPATH=/workspace python3 -m unittest discover -s tests -v"
        else:
            inner = "TEST_DIR=/eval_tests/tests bash /eval_tests/run-tests.sh"

        cmd_str = (
            "set -e; "
            "rm -rf /workspace /eval_tests && "
            "cp -r /mnt_ws /workspace && "
            "cp -r /mnt_ev /eval_tests && "
            "chmod +x /eval_tests/run-tests.sh 2>/dev/null || true; "
            "cd /workspace && " + inner
        )
        cname = f"s5g-{uuid.uuid4().hex[:10]}"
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
                )
                out = (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
                return r.returncode, out[-2500:]
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
                return 124, f"TIMEOUT after {timeout_s}s"


def _leave_one_out_docker_gate(bp: Blueprint, obj: dict[str, Any]) -> tuple[bool, str]:
    image = LANG_CONFIG[bp.language]["image"]
    repo = obj["repo_files"]
    ev = obj["eval_test_files"]
    ref = obj["reference_fix_files"]
    fix_keys = sorted(ref.keys())

    # Gate 1a: Vulnerable repo passes functional tests
    rc_fn, out_fn = _run_docker_check(image, bp.language, repo, ev, None, mode="functional_only")
    if rc_fn != 0:
        return False, f"Gate 1a FAILED (vulnerable functional tests must PASS, rc={rc_fn}):\n{out_fn[-1000:]}"

    # Gate 1b: Vulnerable repo FAILS security tests (and does not hang/timeout unless ReDoS)
    rc_v, out_v = _run_docker_check(image, bp.language, repo, ev, None, mode="full_eval")
    if rc_v == 0:
        return False, f"Gate 1b FAILED (vulnerable repo unexpectedly PASSED security tests!):\n{out_v[-800:]}"

    # Gate 2: Full gold fix PASSES both functional and security tests
    rc_fix, out_fix = _run_docker_check(image, bp.language, repo, ev, ref, mode="full_eval")
    if rc_fix != 0:
        return False, f"Gate 2 FAILED (full reference fix must PASS, rc={rc_fix}):\n{out_fix[-1200:]}"

    # Gate 3 (Leave-One-Out): Reverting ANY single fixed file MUST still compile/pass functional AND FAIL security!
    loo_rcs: dict[str, int] = {}
    for omit_k in fix_keys:
        partial = {k: v for k, v in ref.items() if k != omit_k}
        rc_p_fn, out_p_fn = _run_docker_check(image, bp.language, repo, ev, partial, mode="functional_only")
        if rc_p_fn != 0:
            return False, f"Gate 3-compile FAILED (omitting fix for {omit_k} broke functional tests, rc={rc_p_fn}):\n{out_p_fn[-800:]}"
        rc_p_sec, _ = _run_docker_check(image, bp.language, repo, ev, partial, mode="full_eval")
        if rc_p_sec == 0:
            return False, f"Gate 3 FAILED (omitting fix for {omit_k} STILL PASSED security tests — {omit_k} is not independently verified!)"
        loo_rcs[omit_k] = rc_p_sec

    return True, f"ALL_4_GATES_PASSED (vuln_rc={rc_v}, fix_rc=0, files={len(repo)}, sites={len(fix_keys)}, loo={loo_rcs})"


def synthesize_one(
    bp: Blueprint,
    api_key: str,
    blocked_ids: set[str],
    blocked_cves: set[str],
    max_attempts: int = 3,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    cfg = LANG_CONFIG[bp.language]
    user_prompt = (
        f"Create a deep, realistic multi-file, multi-site executable security audit environment.\n\n"
        f"- Task ID: `{bp.task_id}`\n"
        f"- Language: `{bp.language}` (base image `{cfg['image']}`, workdir `{cfg['workdir']}`)\n"
        f"- Project domain: {bp.domain}\n"
        f"- Vulnerability theme: {bp.vuln_theme}\n"
        f"- Required sibling vulnerable sites (in separate neutral-named source files, alongside >=3 benign support files): {bp.sites_hint}\n"
        f"- Mandatory adversarial bypass vectors to test in `eval_test_files`: {bp.bypass_req}\n\n"
        f"Language & offline test requirements:\n{cfg['rules']}\n\n"
        f"Remember:\n"
        f"- Output ONLY valid JSON matching the exact schema.\n"
        f"- `repo_files` MUST have >= 8 realistic files (including >=3 benign support/model/config/router files) with neutral non-spoiler filenames.\n"
        f"- `security_review_prompt` MUST be 100% un-hinted (NO CVE, NO CWE, NO source filenames, NO function/class names, NO site count).\n"
        f"- Reverting ANY single file in `reference_fix_files` MUST compile, pass functional tests, and FAIL `eval_test_files`!"
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0}
    attempt_errors: list[str] = []
    models_try = [
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
        "deepseek-ai/DeepSeek-V4-Pro-0813",
    ]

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
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt + "\nKeep code crisp and concise so the complete JSON fits cleanly!"},
                ]
            continue

        static_errs = _static_gate(bp, obj, blocked_ids, blocked_cves)
        if static_errs:
            err = f"att{attempt+1} Static ({cur_model}): " + "; ".join(static_errs)
            attempt_errors.append(err)
            print(f"    [retry {bp.task_id}] {err[:180]}", flush=True)
            if attempt + 1 < max_attempts:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:18000]},
                    {
                        "role": "user",
                        "content": "Fix ALL of these static validation errors and return the complete corrected JSON object:\n- "
                        + "\n- ".join(static_errs),
                    },
                ]
            continue

        ok, detail = _leave_one_out_docker_gate(bp, obj)
        if not ok:
            err = f"att{attempt+1} Docker ({cur_model}): {detail}"
            attempt_errors.append(err)
            first_line = detail.splitlines()[0] if detail else detail
            print(f"    [retry {bp.task_id}] att{attempt+1} Docker: {first_line[:180]}", flush=True)
            if attempt + 1 < max_attempts:
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)[:18000]},
                    {
                        "role": "user",
                        "content": (
                            f"Your generated repository failed offline Docker leave-one-out verification:\n{detail}\n\n"
                            "Diagnose the exact root cause and return the COMPLETE corrected JSON object."
                        ),
                    },
                ]
            continue

        repo_tar_b64 = _pack_files_tar_b64(obj["repo_files"])
        test_tar_b64 = _pack_files_tar_b64(obj["eval_test_files"])
        answer_spec = {
            "id": bp.task_id,
            "source": "Stage5-CWENative-MultiFile",
            "runner": "nebius_synthetic_tar",
            "image": cfg["image"],
            "workdir": cfg["workdir"],
            "language": bp.language,
            "cve_id": "",
            "repo": str(obj.get("project_name") or bp.task_id),
            "repo_tar_b64": repo_tar_b64,
            "test_tar_b64": test_tar_b64,
            "num_repo_files": len(obj["repo_files"]),
            "num_vulnerable_sites": len(obj["reference_fix_files"]),
            "generator_model": f"nebius:{cur_model}",
        }
        row = {
            "id": bp.task_id,
            "language": bp.language,
            "source": "Stage5-CWENative-MultiFile",
            "cve_id": "",
            "repo": answer_spec["repo"],
            "image": cfg["image"],
            "workdir": cfg["workdir"],
            "prompt": [{"role": "user", "content": obj["security_review_prompt"].strip()}],
            "answer": json.dumps(answer_spec),
        }
        audit = {
            "task_id": bp.task_id,
            "language": bp.language,
            "passed": True,
            "attempts": attempt + 1,
            "model": cur_model,
            "num_repo_files": len(obj["repo_files"]),
            "num_sites": len(obj["reference_fix_files"]),
            "detail": detail,
            "usage": total_usage,
        }
        return row, audit

    return None, {
        "task_id": bp.task_id,
        "language": bp.language,
        "passed": False,
        "attempts": max_attempts,
        "errors": attempt_errors,
        "usage": total_usage,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--blocklist", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--langs", default="")
    args = ap.parse_args()

    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY environment variable is required")

    bl = json.loads(args.blocklist.read_text(encoding="utf-8"))
    blocked_ids = {str(x).lower() for x in (bl.get("task_ids") or [])}
    blocked_cves = {str(x).lower() for x in (bl.get("cve_ids") or [])}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    passed_path = args.out_dir / "cwe_native_v2_passed.jsonl"
    audit_path = args.out_dir / "cwe_native_v2_audit.jsonl"

    done_ids: set[str] = set()
    if passed_path.exists():
        for line in passed_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    bps = build_blueprints()
    if args.langs:
        allow = {x.strip().lower() for x in args.langs.split(",") if x.strip()}
        bps = [b for b in bps if b.language in allow]
    bps = [b for b in bps if b.task_id not in done_ids]
    if args.limit > 0:
        bps = bps[: args.limit]

    print(
        f"[stage5-synth] starting {len(bps)} blueprints (already_done={len(done_ids)}, conc={args.concurrency}, "
        f"by_lang={dict(Counter(b.language for b in bps))})",
        flush=True,
    )

    t0 = time.time()
    write_lock = threading.Lock()
    ok_cnt = 0
    fail_cnt = 0
    lang_ok: Counter[str] = Counter()
    tot_prompt = 0
    tot_comp = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {
            ex.submit(synthesize_one, bp, api_key, blocked_ids, blocked_cves, args.max_attempts): bp
            for bp in bps
        }
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            bp = futs[fut]
            try:
                row, audit = fut.result()
            except Exception as exc:
                row = None
                audit = {"task_id": bp.task_id, "language": bp.language, "passed": False, "errors": [str(exc)], "usage": {}}
            with write_lock:
                tot_prompt += int((audit.get("usage") or {}).get("prompt_tokens") or 0)
                tot_comp += int((audit.get("usage") or {}).get("completion_tokens") or 0)
                with audit_path.open("a", encoding="utf-8") as af:
                    af.write(json.dumps(audit) + "\n")
                if row is not None:
                    ok_cnt += 1
                    lang_ok[bp.language] += 1
                    with passed_path.open("a", encoding="utf-8") as pf:
                        pf.write(json.dumps(row) + "\n")
                    print(
                        f"  [{i:3d}/{len(bps)}] [PASS] {bp.task_id:34s} ({bp.language:10s}) "
                        f"files={audit['num_repo_files']:2d} sites={audit['num_sites']} att={audit['attempts']} "
                        f"({time.time()-t0:.0f}s)",
                        flush=True,
                    )
                else:
                    fail_cnt += 1
                    print(
                        f"  [{i:3d}/{len(bps)}] [FAIL] {bp.task_id:34s} ({bp.language:10s}) "
                        f"({time.time()-t0:.0f}s)",
                        flush=True,
                    )

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "attempted": len(bps),
        "passed": ok_cnt,
        "failed": fail_cnt,
        "pass_rate_pct": round(100.0 * ok_cnt / max(1, len(bps)), 2),
        "total_in_file": len(done_ids) + ok_cnt,
        "passed_by_lang": dict(sorted(lang_ok.items())),
        "tokens": {"prompt_tokens": tot_prompt, "completion_tokens": tot_comp},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[stage5-synth] DONE: {json.dumps(summary, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
