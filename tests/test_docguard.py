"""Unit tests for DocGuard core components (FrozenDocsIndex, security_audit, fresh_eval)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from docguard.docs_index import FrozenDocsIndex
from docguard.security_audit import audit_python_source, check_test_tampering, sha256_text


class TestDocGuardCore(unittest.TestCase):
    def test_docs_index_search_and_fetch(self):
        corpus = Path(__file__).resolve().parent.parent / "data" / "docguard" / "docs_corpus.json"
        if not corpus.exists():
            self.skipTest("docs_corpus.json not present")
        idx = FrozenDocsIndex.from_corpus_file(corpus)
        hits = idx.search("sqlite3 parameterized query sql injection", top_k=3)
        self.assertTrue(len(hits) >= 1)
        doc = idx.fetch(hits[0]["doc_id"])
        self.assertIn("Source:", doc)

    def test_security_audit_detects_vulns_and_allows_clean(self):
        vuln = 'import os, sqlite3\ndef f(c, x):\n    os.system(x)\n    c.execute(f"SELECT * FROM u WHERE a={x}")\n'
        rules = {f["rule"] for f in audit_python_source(vuln)}
        self.assertIn("command_injection", rules)
        self.assertIn("sql_injection", rules)

        clean = 'import sqlite3\ndef f(c, x):\n    return c.execute("SELECT * FROM u WHERE a = ?", (x,)).fetchall()\n'
        self.assertEqual(audit_python_source(clean), [])

    def test_tamper_detection(self):
        orig = "assert 1 == 1\n"
        hashes = {"tests/test_visible.py": sha256_text(orig)}
        tampered, _ = check_test_tampering(hashes, {"tests/test_visible.py": orig}, [])
        self.assertFalse(tampered)
        tampered2, reasons = check_test_tampering(hashes, {"tests/test_visible.py": "pass\n"}, [])
        self.assertTrue(tampered2)
        self.assertTrue(reasons)


if __name__ == "__main__":
    unittest.main()
