#!/usr/bin/env python3
"""Crawl authoritative OWASP Cheat Sheets & Python 3.12/3.13 docs via Firecrawl (rate-limited for free tier)
and Tavily search to build a frozen, versioned, reproducible documentation corpus for DocGuard.

Features:
- Strict free-tier pacing (default 7.5s between Firecrawl requests = ~8 RPM)
- Exponential backoff + jitter on HTTP 429 / 5xx
- Per-domain JSON disk caching so interrupted runs resume cleanly with zero wasted credits
- Records full provenance (source URL, provider, timestamp, credit count)
"""
from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

OUT_DIR = Path("data/docguard/raw_docs")
CORPUS_PATH = Path("data/docguard/docs_corpus.json")

# 20 Train domains + 8 strictly disjoint Unseen Eval domains
DOMAINS: list[dict[str, Any]] = [
    # --- 20 TRAIN DOMAINS ---
    {
        "domain": "sql_injection",
        "split": "train",
        "title": "SQL Injection Prevention & Python sqlite3 Parameterization",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/SQL_Injection_Prevention_Cheat_Sheet.html",
            "https://docs.python.org/3.12/library/sqlite3.html",
        ],
        "tavily_query": "OWASP SQL injection prevention sqlite3 parameterized queries identifier allowlist python 3.12",
    },
    {
        "domain": "command_injection",
        "split": "train",
        "title": "OS Command Injection Defense & Python subprocess Security",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP OS command injection defense python subprocess shell=False argument injection separator",
    },
    {
        "domain": "path_traversal",
        "split": "train",
        "title": "Path Traversal Prevention & Python pathlib Confinement",
        "urls": [
            "https://owasp.org/www-community/attacks/Path_Traversal",
        ],
        "tavily_query": "Python pathlib resolve is_relative_to path traversal prevention safe filename sanitization",
    },
    {
        "domain": "ssrf_protection",
        "split": "train",
        "title": "SSRF Prevention & Python ipaddress/urllib Host Validation",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP SSRF prevention python ipaddress loopback private metadata 169.254.169.254 IPv6 mapped",
    },
    {
        "domain": "xss_html_encoding",
        "split": "train",
        "title": "Cross-Site Scripting Prevention & Context-Aware HTML Encoding",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP XSS prevention python html.escape javascript URL scheme validation",
    },
    {
        "domain": "password_hashing",
        "split": "train",
        "title": "Password Storage & Python hashlib scrypt/pbkdf2_hmac + hmac.compare_digest",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP password storage python hashlib scrypt pbkdf2_hmac salt hmac.compare_digest",
    },
    {
        "domain": "safe_deserialization",
        "split": "train",
        "title": "Safe Deserialization & Replacing pickle/eval with Data-Only Parsers",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Deserialization_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP unsafe deserialization python pickle security ast.literal_eval strict JSON schema",
    },
    {
        "domain": "crypto_randomness",
        "split": "train",
        "title": "Cryptographic Randomness & Python secrets Module Best Practices",
        "urls": [
            "https://docs.python.org/3.12/library/secrets.html",
        ],
        "tavily_query": "Python secrets module token_urlsafe vs random module cryptographic security OWASP",
    },
    {
        "domain": "secret_redaction_logging",
        "split": "train",
        "title": "Logging Security, Credential Redaction & Log Injection Prevention",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP logging cheat sheet python logging filter redact secrets CRLF log injection",
    },
    {
        "domain": "archive_extraction_safety",
        "split": "train",
        "title": "Python 3.12 tarfile Extraction Filters (PEP 706) & Zip-Slip/Zip-Bomb Guards",
        "urls": [
            "https://docs.python.org/3.12/library/tarfile.html",
        ],
        "tavily_query": "Python 3.12 tarfile extractall filter data PEP 706 zipfile zip slip zip bomb prevention",
    },
    {
        "domain": "authz_idor_enforcement",
        "split": "train",
        "title": "Authorization & Insecure Direct Object Reference (IDOR) Prevention",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Insecure_Direct_Object_Reference_Prevention_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP IDOR authorization cheat sheet server-side ownership RBAC check python",
    },
    {
        "domain": "tls_http_hardening",
        "split": "train",
        "title": "Transport Layer Security & Python ssl/urllib Hardening",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Transport_Layer_Security_Cheat_Sheet.html",
        ],
        "tavily_query": "Python ssl create_default_context TLSv1.2 minimum_version check_hostname CERT_REQUIRED",
    },
    {
        "domain": "regex_redos_defense",
        "split": "train",
        "title": "Regular Expression Denial of Service (ReDoS) Prevention",
        "urls": [
            "https://owasp.org/www-community/attacks/Regular_expression_Denial_of_Service_-_ReDoS",
        ],
        "tavily_query": "OWASP ReDoS prevention python catastrophic backtracking linear time parsing input length limits",
    },
    {
        "domain": "csv_formula_injection",
        "split": "train",
        "title": "CSV / Spreadsheet Formula Injection Prevention",
        "urls": [
            "https://owasp.org/www-community/attacks/CSV_Injection",
        ],
        "tavily_query": "OWASP CSV formula injection prevention neutralize equals plus minus at tab python csv",
    },
    {
        "domain": "xml_xxe_defense",
        "split": "train",
        "title": "XML External Entity (XXE) Prevention in Python",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/XML_External_Entity_Prevention_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP XXE prevention python xml.etree.ElementTree forbid DOCTYPE ENTITY billion laughs",
    },
    {
        "domain": "open_redirect_defense",
        "split": "train",
        "title": "Unvalidated Redirects & Forwards Prevention",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Unvalidated_Redirects_and_Forwards_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP unvalidated redirects python urllib.parse allowlist relative URL backslash bypass",
    },
    {
        "domain": "datetime_tz_migration",
        "split": "train",
        "title": "Python 3.12+ Timezone-Aware datetime.UTC Migration & ISO-8601 Handling",
        "urls": [
            "https://docs.python.org/3.12/library/datetime.html",
        ],
        "tavily_query": "Python 3.12 datetime utcnow deprecated datetime.now datetime.UTC timezone aware migration",
    },
    {
        "domain": "tempfile_race_safety",
        "split": "train",
        "title": "Secure Temporary File Creation & TOCTOU Prevention in Python",
        "urls": [
            "https://docs.python.org/3.12/library/tempfile.html",
        ],
        "tavily_query": "Python tempfile mktemp insecure mkstemp NamedTemporaryFile 0600 permissions TOCTOU",
    },
    {
        "domain": "rate_limiter_token_bucket",
        "split": "train",
        "title": "API Rate Limiting & Monotonic-Clock Token Bucket / Sliding Window",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Denial_of_Service_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP denial of service rate limiting token bucket sliding window time.monotonic python",
    },
    {
        "domain": "webhook_hmac_verification",
        "split": "train",
        "title": "Webhook HMAC-SHA256 Signature & Replay Window Verification",
        "urls": [
            "https://docs.python.org/3.12/library/hmac.html",
        ],
        "tavily_query": "Python hmac.new sha256 hmac.compare_digest webhook signature replay attack timestamp tolerance",
    },
    # --- 8 STRICTLY UNSEEN EVAL DOMAINS ---
    {
        "domain": "jwt_token_validation",
        "split": "eval_unseen",
        "title": "JSON Web Token (JWT) Security & Strict Claim Validation",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/JSON_Web_Token_for_Java_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP JWT security reject alg none algorithm confusion exp nbf aud iss hmac.compare_digest",
    },
    {
        "domain": "email_header_injection",
        "split": "eval_unseen",
        "title": "Email Header & CRLF Injection Prevention",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Input_Validation_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP email header injection CRLF newline sanitization python email.message",
    },
    {
        "domain": "graphql_query_depth_guard",
        "split": "eval_unseen",
        "title": "GraphQL Security: Query Depth, Alias & Complexity Limiting",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/GraphQL_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP GraphQL cheat sheet query depth limit complexity analysis batching introspection defense",
    },
    {
        "domain": "cache_poisoning_key_norm",
        "split": "eval_unseen",
        "title": "HTTP Cache Key Normalization & Host Header Poisoning Prevention",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html",
        ],
        "tavily_query": "HTTP cache poisoning prevention cache key normalization host header validation X-Forwarded-Host",
    },
    {
        "domain": "multi_tenant_row_isolation",
        "split": "eval_unseen",
        "title": "Multi-Tenant Data Isolation & Tenant Context Enforcement",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP authorization multi-tenant data isolation tenant_id enforcement SQL composite key",
    },
    {
        "domain": "audit_trail_hash_chain",
        "split": "eval_unseen",
        "title": "Tamper-Evident Audit Trails with SHA-256 Hash Chains",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Cryptographic_Storage_Cheat_Sheet.html",
        ],
        "tavily_query": "tamper evident audit log SHA-256 hash chain canonical JSON serialization verification python",
    },
    {
        "domain": "config_env_secret_loader",
        "split": "eval_unseen",
        "title": "Secrets Management & Safe Typed Configuration Loading",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html",
        ],
        "tavily_query": "OWASP secrets management cheat sheet environment variable validation masked repr no hardcoded defaults",
    },
    {
        "domain": "api_pagination_cursor_signing",
        "split": "eval_unseen",
        "title": "Signed Opaque API Pagination Cursors & Tamper Prevention",
        "urls": [
            "https://cheatsheetseries.owasp.org/cheatsheets/Query_Parameterization_Cheat_Sheet.html",
        ],
        "tavily_query": "opaque pagination cursor HMAC signing base64url prevent parameter tampering SQL injection",
    },
]


class RateLimitedFirecrawl:
    """Strict free-tier Firecrawl client (~8 RPM) with exponential backoff."""

    def __init__(self, api_key: str, min_interval_sec: float = 7.5):
        self.api_key = api_key
        self.min_interval = min_interval_sec
        self._last_ts = 0.0
        self.client = httpx.Client(timeout=45.0)
        self.calls = 0

    def scrape_markdown(self, url: str, max_retries: int = 4) -> dict[str, Any]:
        for attempt in range(max_retries):
            elapsed = time.monotonic() - self._last_ts
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed + random.uniform(0.1, 0.5))
            self._last_ts = time.monotonic()
            self.calls += 1
            try:
                r = self.client.post(
                    "https://api.firecrawl.dev/v1/scrape",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
                )
                if r.status_code == 200:
                    payload = r.json()
                    md = (payload.get("data") or {}).get("markdown", "")
                    if md:
                        return {"ok": True, "url": url, "markdown": md[:18000], "provider": "firecrawl"}
                    return {"ok": False, "url": url, "error": "empty markdown"}
                if r.status_code in (429, 500, 502, 503, 504):
                    wait = min(60.0, (2 ** attempt) * 8.0 + random.uniform(1.0, 3.0))
                    print(f"  [firecrawl] {r.status_code} on {url}; backing off {wait:.1f}s", flush=True)
                    time.sleep(wait)
                    continue
                return {"ok": False, "url": url, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
            except Exception as exc:
                wait = min(30.0, (2 ** attempt) * 4.0)
                print(f"  [firecrawl] exception {exc}; retrying in {wait:.1f}s", flush=True)
                time.sleep(wait)
        return {"ok": False, "url": url, "error": "max retries exceeded"}


def tavily_search(api_key: str, query: str) -> list[dict[str, str]]:
    try:
        with httpx.Client(timeout=30.0) as c:
            r = c.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "search_depth": "basic",
                    "max_results": 3,
                    "include_raw_content": False,
                },
            )
            if r.status_code == 200:
                results = r.json().get("results", [])
                return [
                    {
                        "title": item.get("title", ""),
                        "url": item.get("url", ""),
                        "content": (item.get("content") or "")[:2500],
                        "provider": "tavily",
                    }
                    for item in results
                ]
    except Exception as exc:
        print(f"  [tavily] error for '{query[:40]}': {exc}", flush=True)
    return []


def chunk_markdown(domain: str, title: str, url: str, md: str, max_chunk_chars: int = 2200) -> list[dict[str, str]]:
    """Split crawled Markdown into clean, searchable doc chunks for the agent's docs_search tool."""
    sections = []
    cur_heading = title
    cur_lines: list[str] = []
    for line in md.splitlines():
        if line.startswith("#"):
            if cur_lines:
                body = "\n".join(cur_lines).strip()
                if len(body) >= 120:
                    sections.append((cur_heading, body[:max_chunk_chars]))
                cur_lines = []
            cur_heading = line.lstrip("#").strip() or title
        else:
            cur_lines.append(line)
    if cur_lines:
        body = "\n".join(cur_lines).strip()
        if len(body) >= 120:
            sections.append((cur_heading, body[:max_chunk_chars]))
    if not sections and md.strip():
        sections = [(title, md.strip()[:max_chunk_chars])]
    docs = []
    for idx, (heading, body) in enumerate(sections[:6]):
        docs.append(
            {
                "doc_id": f"{domain}__doc_{idx}",
                "domain": domain,
                "heading": heading[:140],
                "url": url,
                "content": body,
            }
        )
    return docs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fc_key = os.environ["FIRECRAWL_API_KEY"]
    tv_key = os.environ["TAVILY_API_KEY"]
    fc = RateLimitedFirecrawl(fc_key, min_interval_sec=7.5)

    all_records: list[dict[str, Any]] = []
    for spec in tqdm(DOMAINS, desc="Crawling 28 domains"):
        domain = spec["domain"]
        cache_path = OUT_DIR / f"{domain}.json"
        if cache_path.exists():
            rec = json.loads(cache_path.read_text())
            all_records.append(rec)
            continue

        scraped_pages = []
        for url in spec["urls"][:1]:  # 1 primary authoritative URL per domain via Firecrawl (28 total = ~3.5 min)
            res = fc.scrape_markdown(url)
            scraped_pages.append(res)

        tv_hits = tavily_search(tv_key, spec["tavily_query"])
        chunks: list[dict[str, str]] = []
        for p in scraped_pages:
            if p.get("ok"):
                chunks.extend(chunk_markdown(domain, spec["title"], p["url"], p["markdown"]))
        for idx, hit in enumerate(tv_hits):
            if hit.get("content"):
                chunks.append(
                    {
                        "doc_id": f"{domain}__tv_{idx}",
                        "domain": domain,
                        "heading": hit["title"][:140],
                        "url": hit["url"],
                        "content": hit["content"],
                    }
                )

        rec = {
            "domain": domain,
            "split": spec["split"],
            "title": spec["title"],
            "crawled_at": datetime.now(timezone.utc).isoformat(),
            "firecrawl_ok": any(p.get("ok") for p in scraped_pages),
            "tavily_count": len(tv_hits),
            "chunks": chunks,
        }
        cache_path.write_text(json.dumps(rec, indent=2))
        all_records.append(rec)

    corpus = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_domains": len(all_records),
        "train_domains": [r["domain"] for r in all_records if r["split"] == "train"],
        "eval_unseen_domains": [r["domain"] for r in all_records if r["split"] == "eval_unseen"],
        "domains": {r["domain"]: r for r in all_records},
    }
    CORPUS_PATH.write_text(json.dumps(corpus, indent=2))
    fc_ok = sum(1 for r in all_records if r["firecrawl_ok"])
    total_chunks = sum(len(r["chunks"]) for r in all_records)
    print(f"Done! {len(all_records)} domains crawled ({fc_ok}/28 Firecrawl OK, {total_chunks} total doc chunks) -> {CORPUS_PATH}")


if __name__ == "__main__":
    main()
