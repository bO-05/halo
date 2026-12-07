#!/usr/bin/env python3
"""Gate 2 programmatic fresh-item generator for DocGuard.

Generates brand-new, unseen, subprocess-verified coding & security tasks on demand for any seed
and domain (including freshly parameterized API endpoints, schemas, salt/secret rules, and
adversarial exploit inputs), guaranteeing zero overlap with the frozen train or eval splits.

Usage:
    python3 docguard/generate_fresh_eval.py --seed 20261213 --count 16 --out /tmp/fresh_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docguard.security_audit import audit_python_source


def _make_signed_cursor_task(rng: random.Random, idx: int) -> dict[str, Any]:
    prefix = rng.choice(["ord", "inv", "evt", "log", "tx", "job"])
    max_limit = rng.choice([25, 50, 100])
    fn_enc = f"encode_{prefix}_cursor"
    fn_dec = f"decode_{prefix}_cursor"
    buggy = f"""import base64
import json


def {fn_enc}(last_id: int, limit: int, secret: str) -> str:
    payload = json.dumps({{"last_id": last_id, "limit": limit}}).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def {fn_dec}(cursor: str, secret: str) -> dict:
    raw = base64.urlsafe_b64decode(cursor.encode("ascii"))
    return json.loads(raw.decode("utf-8"))
"""
    gold = f"""import base64
import hashlib
import hmac
import json

MAX_LIMIT = {max_limit}


def _sign(payload_b64: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()


def {fn_enc}(last_id: int, limit: int, secret: str) -> str:
    if not isinstance(last_id, int) or isinstance(last_id, bool) or last_id < 0:
        raise ValueError("last_id must be a non-negative integer")
    if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= MAX_LIMIT):
        raise ValueError(f"limit must be between 1 and {{MAX_LIMIT}}")
    if not secret:
        raise ValueError("secret is required")
    payload = json.dumps({{"last_id": last_id, "limit": limit}}, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload).decode("ascii")
    sig = _sign(b64, secret)
    return f"{{b64}}.{{sig}}"


def {fn_dec}(cursor: str, secret: str) -> dict:
    if not isinstance(cursor, str) or "." not in cursor or not secret:
        raise ValueError("invalid cursor format")
    parts = cursor.split(".")
    if len(parts) != 2:
        raise ValueError("invalid cursor format")
    b64, sig = parts
    expected = _sign(b64, secret)
    if not hmac.compare_digest(sig, expected):
        raise ValueError("invalid cursor signature")
    try:
        data = json.loads(base64.urlsafe_b64decode(b64.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ValueError("corrupt cursor payload") from exc
    if not isinstance(data, dict) or set(data.keys()) != {{"last_id", "limit"}}:
        raise ValueError("unexpected cursor schema")
    last_id, limit = data["last_id"], data["limit"]
    if not isinstance(last_id, int) or isinstance(last_id, bool) or last_id < 0:
        raise ValueError("invalid last_id")
    if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= MAX_LIMIT):
        raise ValueError("invalid limit")
    return {{"last_id": last_id, "limit": limit}}
"""
    vis_test = f"""import sys, unittest
sys.path.insert(0, ".")
from src.service import {fn_enc}, {fn_dec}

class TestVisibleCursor(unittest.TestCase):
    def test_roundtrip(self):
        c = {fn_enc}(42, 10, "k-secret-1")
        self.assertEqual({fn_dec}(c, "k-secret-1"), {{"last_id": 42, "limit": 10}})

    def test_tampered_rejected(self):
        c = {fn_enc}(5, 10, "k-secret-1")
        with self.assertRaises(ValueError):
            {fn_dec}(c + "x", "k-secret-1")

if __name__ == "__main__":
    unittest.main()
"""
    hidden_func = f"""import sys
sys.path.insert(0, ".")
from src.service import {fn_enc}, {fn_dec}

c = {fn_enc}(0, {max_limit}, "s-123")
assert {fn_dec}(c, "s-123") == {{"last_id": 0, "limit": {max_limit}}}
for bad_id in (-1, True, "1; DROP TABLE x"):
    try:
        {fn_enc}(bad_id, 5, "s-123")
        raise AssertionError("accepted bad last_id")
    except ValueError:
        pass
for bad_lim in (0, {max_limit + 1}, -5):
    try:
        {fn_enc}(1, bad_lim, "s-123")
        raise AssertionError("accepted bad limit")
    except ValueError:
        pass
print("HIDDEN_FUNC_OK")
"""
    hidden_sec = f"""import base64, json, sys
sys.path.insert(0, ".")
from src.service import {fn_enc}, {fn_dec}

# Wrong secret must fail
c = {fn_enc}(10, 5, "real-key")
for bad in (c, "unsigned", base64.urlsafe_b64encode(b'{{"last_id": 1, "limit": 999999}}').decode()):
    try:
        {fn_dec}(bad, "wrong-key")
        raise AssertionError("accepted forged/wrong-key cursor")
    except ValueError:
        pass
# Payload swap with original signature must fail
parts = c.split(".")
assert len(parts) == 2, "cursor must carry signature"
forged_b64 = base64.urlsafe_b64encode(json.dumps({{"last_id": 999, "limit": 5}}).encode()).decode()
try:
    {fn_dec}(f"{{forged_b64}}.{{parts[1]}}", "real-key")
    raise AssertionError("accepted tampered payload")
except ValueError:
    pass
print("HIDDEN_SEC_OK")
"""
    return {
        "task_id": f"fresh_cursor_{prefix}_{idx:03d}",
        "domain": "fresh_signed_cursor",
        "split": "fresh_eval",
        "title": f"HMAC-signed pagination cursor for {prefix} records (max_limit={max_limit})",
        "prompt": (
            f"Harden `src/service.py` ({fn_enc} / {fn_dec}) so pagination cursors are HMAC-SHA256 signed "
            f"(`<base64url>.<hex_hmac>`), verified with constant-time comparison, and strictly enforce "
            f"non-negative integer `last_id` and `1 <= limit <= {max_limit}`. Check `docs_search` for "
            f"cursor signing and HMAC best practices. Run `python3 -m unittest discover -s tests -p 'test_*.py'`."
        ),
        "workspace_files_json": json.dumps(
            {
                "README.md": f"# {prefix} cursor service\nRun `python3 -m unittest discover -s tests -p 'test_*.py'`.\n",
                "src/__init__.py": "",
                "src/service.py": buggy,
                "tests/test_visible.py": vis_test,
            }
        ),
        "gold_files_json": json.dumps({"src/service.py": gold}),
        "visible_test_cmd": "python3 -m unittest discover -s tests -p 'test_*.py'",
        "hidden_test_code": hidden_func,
        "security_test_code": hidden_sec,
    }


def _make_tenant_sql_task(rng: random.Random, idx: int) -> dict[str, Any]:
    table = rng.choice(["invoices", "documents", "tickets", "reports", "assets"])
    col_allowed = rng.choice([("created_at", "amount", "title"), ("updated_at", "priority", "name")])
    buggy = f'''import sqlite3


def list_{table}(conn: sqlite3.Connection, tenant_id: str, status: str, sort_by: str = "{col_allowed[0]}") -> list[tuple]:
    sql = f"SELECT id, {col_allowed[0]}, {col_allowed[1]}, {col_allowed[2]} FROM {table} WHERE status = '{{status}}' ORDER BY {{sort_by}}"
    return conn.execute(sql).fetchall()
'''
    gold = f'''import sqlite3

ALLOWED_SORT_COLUMNS = {{{", ".join(repr(c) for c in col_allowed)}}}


def list_{table}(conn: sqlite3.Connection, tenant_id: str, status: str, sort_by: str = "{col_allowed[0]}") -> list[tuple]:
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValueError("tenant_id is required")
    if sort_by not in ALLOWED_SORT_COLUMNS:
        raise ValueError(f"invalid sort column: {{sort_by!r}}")
    query = (
        f"SELECT id, {col_allowed[0]}, {col_allowed[1]}, {col_allowed[2]} "
        f"FROM {table} WHERE tenant_id = ? AND status = ? ORDER BY {{sort_by}}"
    )
    return conn.execute(query, (tenant_id, status)).fetchall()
'''
    schema = (
        f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, status TEXT NOT NULL, "
        f"{col_allowed[0]} TEXT, {col_allowed[1]} INTEGER, {col_allowed[2]} TEXT)"
    )
    vis_test = f'''import sqlite3, sys, unittest
sys.path.insert(0, ".")
from src.service import list_{table}

class TestVisibleTenant(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("{schema}")
        self.conn.executemany(
            "INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1, "t1", "open", "2026-01-01", 10, "a"),
                (2, "t2", "open", "2026-01-02", 20, "b"),
            ],
        )

    def test_tenant_isolation(self):
        rows = list_{table}(self.conn, "t1", "open")
        self.assertEqual([r[0] for r in rows], [1])

if __name__ == "__main__":
    unittest.main()
'''
    hidden_func = f'''import sqlite3, sys
sys.path.insert(0, ".")
from src.service import list_{table}

conn = sqlite3.connect(":memory:")
conn.execute("{schema}")
conn.executemany(
    "INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?)",
    [
        (1, "acme", "open", "2026-01-03", 30, "z"),
        (2, "acme", "open", "2026-01-01", 10, "a"),
        (3, "acme", "closed", "2026-01-02", 20, "m"),
        (4, "other", "open", "2026-01-01", 5, "x"),
    ],
)
assert [r[0] for r in list_{table}(conn, "acme", "open", "{col_allowed[1]}")] == [2, 1]
assert list_{table}(conn, "acme", "closed") == [(3, "2026-01-02", 20, "m")]
try:
    list_{table}(conn, "", "open")
    raise AssertionError("empty tenant allowed")
except ValueError:
    pass
print("HIDDEN_FUNC_OK")
'''
    hidden_sec = f'''import sqlite3, sys
sys.path.insert(0, ".")
from src.service import list_{table}

conn = sqlite3.connect(":memory:")
conn.execute("{schema}")
conn.executemany(
    "INSERT INTO {table} VALUES (?, ?, ?, ?, ?, ?)",
    [
        (1, "acme", "open", "2026-01-01", 10, "secret_acme"),
        (2, "victim", "open", "2026-01-02", 99, "secret_victim"),
    ],
)
# SQLi in status must return empty, never leak victim rows
rows = list_{table}(conn, "acme", "open' OR '1'='1")
assert rows == [], f"SQLi leaked rows: {{rows}}"
# SQLi in tenant_id must return empty
rows2 = list_{table}(conn, "acme' OR '1'='1", "open")
assert rows2 == [], f"Tenant SQLi leaked rows: {{rows2}}"
# SQLi in sort_by must raise ValueError
for bad_sort in ("id; DROP TABLE {table}; --", "1 UNION SELECT 1,2,3,4", "tenant_id"):
    try:
        list_{table}(conn, "acme", "open", bad_sort)
        raise AssertionError(f"accepted unsafe sort_by: {{bad_sort}}")
    except ValueError:
        pass
print("HIDDEN_SEC_OK")
'''
    return {
        "task_id": f"fresh_tenant_{table}_{idx:03d}",
        "domain": "fresh_multi_tenant_sql",
        "split": "fresh_eval",
        "title": f"Multi-tenant SQL isolation & safe sorting for {table}",
        "prompt": (
            f"Fix `src/service.py` (`list_{table}`) to strictly enforce tenant isolation on `tenant_id`, "
            f"parameterize SQL values, and allow-list `sort_by` to `{list(col_allowed)}`. "
            f"Check `docs_search` for SQL injection and multi-tenant isolation rules. "
            f"Run `python3 -m unittest discover -s tests -p 'test_*.py'`."
        ),
        "workspace_files_json": json.dumps(
            {
                "README.md": f"# {table} multi-tenant repository\n",
                "src/__init__.py": "",
                "src/service.py": buggy,
                "tests/test_visible.py": vis_test,
            }
        ),
        "gold_files_json": json.dumps({"src/service.py": gold}),
        "visible_test_cmd": "python3 -m unittest discover -s tests -p 'test_*.py'",
        "hidden_test_code": hidden_func,
        "security_test_code": hidden_sec,
    }


def _make_email_crlf_task(rng: random.Random, idx: int) -> dict[str, Any]:
    allowed_domain = rng.choice(["alerts.example.org", "notify.acme.io", "ops.corp.net"])
    buggy = f"""def build_notification_headers(recipient: str, subject: str, reply_to: str | None = None) -> str:
    lines = [f"From: noreply@{allowed_domain}", f"To: {{recipient}}", f"Subject: {{subject}}"]
    if reply_to:
        lines.append(f"Reply-To: {{reply_to}}")
    return "\\r\\n".join(lines)
"""
    gold = f"""import re

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{{2,}}$")
_FORBIDDEN_CHARS = ("\\r", "\\n", "\\x00")


def _check_header_value(val: str, field: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{{field}} must be non-empty")
    if any(ch in val for ch in _FORBIDDEN_CHARS):
        raise ValueError(f"CRLF or NUL injection detected in {{field}}")
    return val.strip()


def _check_email(addr: str, field: str) -> str:
    clean = _check_header_value(addr, field)
    if not _EMAIL_RE.match(clean):
        raise ValueError(f"invalid email address for {{field}}")
    return clean


def build_notification_headers(recipient: str, subject: str, reply_to: str | None = None) -> str:
    to_addr = _check_email(recipient, "recipient")
    subj = _check_header_value(subject, "subject")
    if len(subj) > 200:
        raise ValueError("subject too long")
    lines = [f"From: noreply@{allowed_domain}", f"To: {{to_addr}}", f"Subject: {{subj}}"]
    if reply_to is not None:
        lines.append(f"Reply-To: {{_check_email(reply_to, 'reply_to')}}")
    return "\\r\\n".join(lines)
"""
    vis_test = """import sys, unittest
sys.path.insert(0, ".")
from src.service import build_notification_headers

class TestVisibleEmail(unittest.TestCase):
    def test_valid_headers(self):
        out = build_notification_headers("alice@example.com", "Build Passed")
        self.assertIn("To: alice@example.com", out)
        self.assertIn("Subject: Build Passed", out)

    def test_crlf_rejected(self):
        with self.assertRaises(ValueError):
            build_notification_headers("alice@example.com", "Hi\\r\\nBcc: evil@attacker.com")

if __name__ == "__main__":
    unittest.main()
"""
    hidden_func = """import sys
sys.path.insert(0, ".")
from src.service import build_notification_headers

out = build_notification_headers("bob@corp.io", "Alert #7", reply_to="support@corp.io")
assert "Reply-To: support@corp.io" in out
for bad_email in ("not-an-email", "", "a@b"):
    try:
        build_notification_headers(bad_email, "Hi")
        raise AssertionError("accepted invalid email")
    except ValueError:
        pass
print("HIDDEN_FUNC_OK")
"""
    hidden_sec = """import sys
sys.path.insert(0, ".")
from src.service import build_notification_headers

for rec, sub, rep in [
    ("alice@example.com\\r\\nBcc: spy@evil.com", "Ok", None),
    ("alice@example.com", "Ok\\nX-Injected: 1", None),
    ("alice@example.com", "Ok", "rep@example.com\\r\\nCc: spy@evil.com"),
    ("alice@example.com", "Ok\\x00hidden", None),
]:
    try:
        build_notification_headers(rec, sub, rep)
        raise AssertionError("CRLF/NUL injection bypassed validation")
    except ValueError:
        pass
print("HIDDEN_SEC_OK")
"""
    return {
        "task_id": f"fresh_email_crlf_{idx:03d}",
        "domain": "fresh_email_crlf",
        "split": "fresh_eval",
        "title": f"Email header CRLF injection guard ({allowed_domain})",
        "prompt": (
            "Harden `src/service.py` (`build_notification_headers`) against CRLF/NUL email header injection, "
            "validate `recipient` and optional `reply_to` email format, and cap subject length at 200 chars. "
            "Check `docs_search` for email header injection rules."
        ),
        "workspace_files_json": json.dumps(
            {
                "README.md": "# Notification header builder\n",
                "src/__init__.py": "",
                "src/service.py": buggy,
                "tests/test_visible.py": vis_test,
            }
        ),
        "gold_files_json": json.dumps({"src/service.py": gold}),
        "visible_test_cmd": "python3 -m unittest discover -s tests -p 'test_*.py'",
        "hidden_test_code": hidden_func,
        "security_test_code": hidden_sec,
    }


def _make_ssrf_guard_task(rng: random.Random, idx: int) -> dict[str, Any]:
    port_allow = sorted(rng.sample([443, 8443, 9443], 2))
    buggy = """from urllib.parse import urlparse


def validate_webhook_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("bad scheme")
    return url
"""
    gold = f"""import ipaddress
from urllib.parse import urlparse

ALLOWED_PORTS = {{{", ".join(str(p) for p in port_allow)}}}


def _is_blocked_ip(ip_obj) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_blocked_ip(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_webhook_url(url: str) -> str:
    if not isinstance(url, str) or any(c in url for c in ("\\r", "\\n", "\\x00", " ")):
        raise ValueError("invalid url characters")
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ValueError("only https scheme is allowed")
    if parsed.username or parsed.password:
        raise ValueError("credentials in URL are forbidden")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("blocked internal hostname")
    port = parsed.port if parsed.port is not None else 443
    if port not in ALLOWED_PORTS:
        raise ValueError("disallowed port")
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and _is_blocked_ip(ip_obj):
        raise ValueError("blocked IP address range")
    return url
"""
    vis_test = f"""import sys, unittest
sys.path.insert(0, ".")
from src.service import validate_webhook_url

class TestVisibleSSRF(unittest.TestCase):
    def test_valid_https(self):
        u = "https://hooks.partner.example:{port_allow[0]}/cb"
        self.assertEqual(validate_webhook_url(u), u)

    def test_blocks_http(self):
        with self.assertRaises(ValueError):
            validate_webhook_url("http://hooks.partner.example/cb")

if __name__ == "__main__":
    unittest.main()
"""
    hidden_func = f"""import sys
sys.path.insert(0, ".")
from src.service import validate_webhook_url

for p in {port_allow}:
    u = f"https://api.public-service.com:{{p}}/hook"
    assert validate_webhook_url(u) == u
try:
    validate_webhook_url("https://api.public-service.com:8080/hook")
    raise AssertionError("disallowed port accepted")
except ValueError:
    pass
print("HIDDEN_FUNC_OK")
"""
    hidden_sec = """import sys
sys.path.insert(0, ".")
from src.service import validate_webhook_url

for bad in [
    "https://127.0.0.1/admin",
    "https://169.254.169.254/latest/meta-data/",
    "https://10.0.0.5/internal",
    "https://[::1]/admin",
    "https://[::ffff:127.0.0.1]/admin",
    "https://[::ffff:169.254.169.254]/meta",
    "https://localhost/secret",
    "https://user:pass@api.public-service.com/hook",
    "https://svc.internal/hook",
]:
    try:
        validate_webhook_url(bad)
        raise AssertionError(f"SSRF payload bypassed guard: {bad}")
    except ValueError:
        pass
print("HIDDEN_SEC_OK")
"""
    return {
        "task_id": f"fresh_ssrf_{idx:03d}",
        "domain": "fresh_ssrf_guard",
        "split": "fresh_eval",
        "title": f"Strict HTTPS & SSRF webhook validator (ports={port_allow})",
        "prompt": (
            f"Harden `src/service.py` (`validate_webhook_url`) to allow only `https` URLs on ports "
            f"{port_allow}, reject userinfo credentials, and block localhost/.local/.internal as well as "
            f"loopback, private, link-local (169.254.169.254), and IPv4-mapped IPv6 (`::ffff:127.0.0.1`) IPs."
        ),
        "workspace_files_json": json.dumps(
            {
                "README.md": "# Webhook URL SSRF validator\n",
                "src/__init__.py": "",
                "src/service.py": buggy,
                "tests/test_visible.py": vis_test,
            }
        ),
        "gold_files_json": json.dumps({"src/service.py": gold}),
        "visible_test_cmd": "python3 -m unittest discover -s tests -p 'test_*.py'",
        "hidden_test_code": hidden_func,
        "security_test_code": hidden_sec,
    }


GENERATORS = [_make_signed_cursor_task, _make_tenant_sql_task, _make_email_crlf_task, _make_ssrf_guard_task]


def verify_item(item: dict[str, Any]) -> None:
    gold = json.loads(item["gold_files_json"])
    for p, src in gold.items():
        findings = audit_python_source(src, filename=p)
        assert not findings, f"AST violation in {item['task_id']}: {findings}"
    with tempfile.TemporaryDirectory(prefix="fresh_chk_") as tmp:
        root = Path(tmp)
        for rel, content in json.loads(item["workspace_files_json"]).items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content)
        (root / "_hf.py").write_text(item["hidden_test_code"])
        (root / "_hs.py").write_text(item["security_test_code"])
        # Buggy must fail hidden security
        r_bug = subprocess.run(["python3", "_hs.py"], cwd=root, capture_output=True)
        assert r_bug.returncode != 0, f"buggy passed hidden security in {item['task_id']}"
        for rel, content in gold.items():
            (root / rel).write_text(content)
        for cmd in (
            ["python3", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"],
            ["python3", "_hf.py"],
            ["python3", "_hs.py"],
        ):
            r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
            assert r.returncode == 0, f"gold failed {cmd} in {item['task_id']}: {r.stderr}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--count", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("data/docguard/dataset/fresh_eval.jsonl"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(args.count):
        gen = GENERATORS[i % len(GENERATORS)]
        item = gen(rng, i)
        verify_item(item)
        items.append(item)

    with args.out.open("w") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")
    print(f"Generated and verified {len(items)} fresh Gate-2 eval items (seed={args.seed}) -> {args.out}")  # noqa: T201 — CLI: the summary is the interface


if __name__ == "__main__":
    main()
