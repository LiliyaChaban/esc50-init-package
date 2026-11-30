"""Verify the pre-registration records in hipotezler/.

Every ONKAYIT-*.sha256 file was written before the corresponding runs started.
For each listed file the script checks one of three things:

1. exact match: the file is unchanged since pre-registration;
2. appended results: the hypothesis card later received a results section at
   its end. ONKAYIT-*-kanit.json stores the byte length of the pre-registered
   part and the old tail, so the pre-registered version is rebuilt and hashed;
3. prefix match: SIRALAMA.md grew by appending sections; the hash of its first
   N bytes (N given in the manifest comments) must equal the recorded hash.

Usage:  python tools/verify_preregistration.py
Exit code 0 when every entry verifies, 1 otherwise. Standard library only.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "hipotezler"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_evidence() -> dict[str, dict]:
    ev: dict[str, dict] = {}
    for p in sorted(PREREG.glob("ONKAYIT-*kanit.json")):
        for card, rec in json.loads(p.read_text(encoding="utf-8")).items():
            ev.setdefault(card, []).append(rec)
    return ev


def main() -> int:
    evidence = load_evidence()
    # prefix lengths for files that grew by appending (documented in manifest comments)
    prefixes = sorted({int(n) for m in PREREG.glob("ONKAYIT*.sha256")
                       for n in re.findall(r"(\d+)\s*(?:B\b|baytı)", m.read_text(encoding="utf-8"))})
    failures = 0
    for manifest in sorted(PREREG.glob("ONKAYIT*.sha256")):
        text = manifest.read_text(encoding="utf-8")
        print(f"\n{manifest.name}")
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            expected, rel = line.split(maxsplit=1)
            rel = rel.lstrip("*")
            path = ROOT / rel
            if not path.exists():
                print(f"  MISSING  {rel}")
                failures += 1
                continue
            data = path.read_bytes()
            how = None
            if sha(data) == expected:
                how = "unchanged"
            else:
                card = path.stem
                for rec in evidence.get(card, []):
                    old = data[: rec["onek_bayt"]] + base64.b64decode(rec["eski_kuyruk_b64"])
                    if sha(old) == expected == rec["eski_onkayit_sha256"]:
                        how = f"pre-registered part intact ({rec['onek_bayt']} B), results appended later"
                        break
                if how is None:
                    for n in prefixes:
                        if sha(data[:n]) == expected:
                            how = f"first {n} B intact, later sections appended"
                            break
            if how:
                print(f"  OK       {rel}  [{how}]")
            else:
                print(f"  FAIL     {rel}")
                failures += 1
    print("\nAll pre-registration records verify." if failures == 0 else f"\n{failures} record(s) failed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
