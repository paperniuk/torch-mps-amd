#!/usr/bin/env python3
"""Generate a PEP 503 static wheel index backed by GitHub Releases.

Optionally uploads local wheel files to a GitHub Release via `gh`, records
their SHA-256 digests in `releases.json`, and regenerates `docs/whl/` HTML
files for GitHub Pages.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import subprocess
from pathlib import Path


def normalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_wheel_pkg(filename: str) -> str:
    # PEP 427: {distribution}-{version}(-{build tag})?-{python}-{abi}-{platform}.whl
    dist = filename.split("-", 1)[0]
    return normalize_pkg_name(dist)


def upload_to_github_release(repo: str, tag: str, wheels: list[Path], title: str | None) -> None:
    view = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repo],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if view.returncode != 0:
        cmd = ["gh", "release", "create", tag, "--repo", repo, "--title", title or tag, "--notes", f"Release {tag}"]
        cmd.extend(str(w) for w in wheels)
        subprocess.run(cmd, check=True)
    else:
        cmd = ["gh", "release", "upload", tag, "--repo", repo, "--clobber"]
        cmd.extend(str(w) for w in wheels)
        subprocess.run(cmd, check=True)


def render_root_index(packages: list[str]) -> str:
    lines = [
        "<!DOCTYPE html>",
        "<html lang=\"en\">",
        "<head><meta charset=\"utf-8\"><title>torch-mps-amd Wheel Index</title></head>",
        "<body>",
        "<h1>torch-mps-amd Simple Index</h1>",
    ]
    for pkg in sorted(packages):
        esc = html.escape(pkg)
        lines.append(f'  <a href="{esc}/">{esc}</a><br>')
    lines.extend(["</body>", "</html>", ""])
    return "\n".join(lines)


def render_pkg_index(pkg: str, entries: list[dict[str, str]]) -> str:
    lines = [
        "<!DOCTYPE html>",
        "<html lang=\"en\">",
        f"<head><meta charset=\"utf-8\"><title>Links for {html.escape(pkg)}</title></head>",
        "<body>",
        f"<h1>Links for {html.escape(pkg)}</h1>",
    ]
    for entry in sorted(entries, key=lambda e: e["filename"]):
        href = f'{entry["url"]}#sha256={entry["sha256"]}'
        lines.append(f'  <a href="{html.escape(href)}">{html.escape(entry["filename"])}</a><br>')
    lines.extend(["</body>", "</html>", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update PEP 503 wheel index for torch-mps-amd.")
    parser.add_argument("--repo", required=True, help="GitHub repo in owner/name format")
    parser.add_argument("--tag", required=True, help="GitHub Release tag (e.g. v2.13.0-r1)")
    parser.add_argument("--wheels-dir", type=Path, required=True, help="Directory containing .whl files")
    parser.add_argument("--index-dir", type=Path, default=Path("docs/whl"), help="Output PEP 503 directory")
    parser.add_argument("--title", default=None, help="Optional GitHub Release title")
    parser.add_argument("--upload", action="store_true", help="Upload wheels via `gh release` before updating index")
    args = parser.parse_args()

    wheels = sorted(p for p in args.wheels_dir.glob("*.whl") if p.is_file())
    if not wheels:
        raise SystemExit(f"No .whl files found in {args.wheels_dir}")

    if args.upload:
        upload_to_github_release(args.repo, args.tag, wheels, args.title)

    args.index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.index_dir / "releases.json"
    if manifest_path.exists():
        manifest: dict[str, list[dict[str, str]]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {}

    for whl in wheels:
        pkg = parse_wheel_pkg(whl.name)
        digest = sha256_file(whl)
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{whl.name}"
        entries = [e for e in manifest.get(pkg, []) if e["filename"] != whl.name]
        entries.append({"filename": whl.name, "tag": args.tag, "sha256": digest, "url": url})
        manifest[pkg] = sorted(entries, key=lambda e: e["filename"])
        print(f"Indexed {pkg}: {whl.name} (sha256={digest[:12]}...)")

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.index_dir / "index.html").write_text(render_root_index(list(manifest.keys())), encoding="utf-8")

    for pkg, entries in manifest.items():
        pkg_dir = args.index_dir / pkg
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "index.html").write_text(render_pkg_index(pkg, entries), encoding="utf-8")

    print(f"Updated PEP 503 index in {args.index_dir}")


if __name__ == "__main__":
    main()
