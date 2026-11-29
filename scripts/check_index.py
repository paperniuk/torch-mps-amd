#!/usr/bin/env python3
"""Validate the PEP 503 wheel index in docs/whl against docs/whl/releases.json.

Checks that every package page lists exactly the wheels in releases.json, that each link points at
the GitHub release asset for its tag with a well-formed sha256 fragment, and that wheel filenames
are valid. With --online, also checks via the GitHub API (needs `gh` with a token) that each
release asset exists and that its sha256 digest matches the index.
"""

import argparse
import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WHL = ROOT / "docs" / "whl"
REPO = "paperniuk/torch-mps-amd"
REPO_URL = f"https://github.com/{REPO}"
WHEEL_RE = re.compile(r"^(?P<name>[A-Za-z0-9_]+)-(?P<ver>[^-]+)-(?:cp\d+-cp\d+|py3-none)-macosx_\d+_\d+_x86_64\.whl$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self.hrefs += [v for k, v in attrs if k == "href" and v]


def links(path: Path) -> list[str]:
    parser = Links()
    parser.feed(path.read_text())
    return parser.hrefs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--online", action="store_true", help="check release assets and digests via the GitHub API")
    args = ap.parse_args()

    errors: list[str] = []
    releases = json.loads((WHL / "releases.json").read_text())
    assets: dict[str, dict[str, str | None] | None] = {}

    root_links = sorted(h.rstrip("/") for h in links(WHL / "index.html"))
    if root_links != sorted(releases):
        errors.append(f"docs/whl/index.html lists {root_links}, releases.json has {sorted(releases)}")

    for pkg, entries in releases.items():
        expected = set()
        for e in entries:
            fn, sha, tag, url = e["filename"], e["sha256"], e["tag"], e["url"]
            m = WHEEL_RE.match(fn)
            if not m or m["name"].lower() != pkg.replace("-", "_").lower():
                errors.append(f"{pkg}: bad wheel filename {fn}")
            if not SHA_RE.match(sha):
                errors.append(f"{pkg}: bad sha256 for {fn}")
            if url != f"{REPO_URL}/releases/download/{tag}/{fn}":
                errors.append(f"{pkg}: url does not match tag/filename: {url}")
            expected.add(f"{url}#sha256={sha}")

        page = WHL / pkg / "index.html"
        if not page.exists():
            errors.append(f"missing {page.relative_to(ROOT)}")
            continue
        listed = links(page)
        if len(listed) != len(set(listed)):
            errors.append(f"{pkg}: duplicate links in index.html")
        if set(listed) != expected:
            for h in sorted(set(listed) - expected):
                errors.append(f"{pkg}: index.html link not in releases.json: {h}")
            for h in sorted(expected - set(listed)):
                errors.append(f"{pkg}: releases.json entry missing from index.html: {h}")

        if args.online:
            for e in entries:
                if e["tag"] not in assets:
                    out = subprocess.run(
                        ["gh", "api", f"repos/{REPO}/releases/tags/{e['tag']}", "--jq", ".assets"],
                        capture_output=True,
                        text=True,
                    )
                    assets[e["tag"]] = (
                        {a["name"]: a.get("digest") for a in json.loads(out.stdout)} if out.returncode == 0 else None
                    )
                tag_assets = assets[e["tag"]]
                if tag_assets is None:
                    errors.append(f"{pkg}: release {e['tag']} not found")
                elif e["filename"] not in tag_assets:
                    errors.append(f"{pkg}: {e['filename']} is not an asset of release {e['tag']}")
                elif tag_assets[e["filename"]] not in (None, f"sha256:{e['sha256']}"):
                    errors.append(f"{pkg}: sha256 of uploaded {e['filename']} differs from the index")

    n = sum(len(v) for v in releases.values())
    if errors:
        for err in errors:
            print(f"::error::{err}")
        return 1
    print(f"index OK: {len(releases)} packages, {n} wheels" + (" (release assets and digests verified)" if args.online else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
