#!/usr/bin/env python3
"""Fetch, check and verify leaderboard trajectories for S3 upload.

Used by .github/workflows/upload-trajectories.yml. Standard library only, so
the workflow runs it with ``python3 -I`` and never imports anything from the
downloaded data. Every subcommand treats the downloaded files as untrusted:
it reads them as bytes and never executes, sources or imports them.

Subcommands:
  validate       check workflow inputs and print values for $GITHUB_OUTPUT
  fetch          download a gs://, hf:// or https:// archive source
  check          run the content checks on a downloaded directory
  stage          lay out the checked files for upload (as-is or 2.0 matrix)
  verify-upload  compare an S3 listing with the local upload directory
  summary        write the job summary

Messages name the file and the reason. They never print a matched secret.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import mmap
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

BUCKET = "sierra-tau-bench-public"

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{2,120}$")
GS_RE = re.compile(r"^gs://([a-z0-9][a-z0-9._-]{1,220}[a-z0-9])(/[A-Za-z0-9._=+/-]*)?$")
HF_RE = re.compile(
    r"^hf://datasets/([A-Za-z0-9][A-Za-z0-9._-]{0,95})/([A-Za-z0-9][A-Za-z0-9._-]{0,95})"
    r"(/[A-Za-z0-9._=+/-]*)?$"
)
HTTPS_RE = re.compile(
    r"^https://([A-Za-z0-9][A-Za-z0-9.-]{0,252})(:[0-9]{1,5})?"
    r"(/[A-Za-z0-9._~%+=/-]*\.(?:tar\.gz|tgz|zip))(\?[A-Za-z0-9._~%+=&-]*)?$"
)
REL_PATH_RE = re.compile(r"^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$")

ALLOWED_EXTENSIONS = {".json", ".jsonl", ".wav", ".mp3", ".flac", ".ogg", ".opus"}
# Audio label tracks that tau2 writes next to each call's audio
# (src/tau2/voice/synthesis/conversation_builder.py).
LABELS_SUFFIX = "_labels.txt"
TOP_LEVEL_README = "README.md"
TEXT_EXTENSIONS = {".json", ".jsonl", ".txt", ".md"}

DOMAIN_TOKEN_RE = re.compile(
    r"(airline|retail|telecom|banking|mock|intake|entity)", re.IGNORECASE
)
LANGUAGE_DIR_RE = re.compile(r"^[a-z]{2,3}([-_][A-Za-z0-9]{2,8})?$")
# A 2.0 matrix root holds one <language>-<domain> folder per cell; S3 stores
# each cell at trajectories/<language>/<domain>/ (see evidence_cells in
# src/tau2/scripts/leaderboard/benchmark_package.py).
MATRIX_CELL_RE = re.compile(r"^([a-z]{2,3})-([a-z][a-z0-9_]*)$")
MATRIX_MARKER = "benchmark-frame.json"
LAYOUTS = ("auto", "as-is", "matrix")

# Each pattern starts with a literal, which keeps the scan fast on GBs of JSON.
# Boundaries are checked in code rather than with look-behind for the same reason.
KEY_PATTERNS = [
    ("sk- key", re.compile(rb"sk-[A-Za-z0-9_-]{20,}"), b"A-Za-z0-9_-"),
    ("AKIA access key id", re.compile(rb"AKIA[A-Z0-9]{16}"), b"A-Z0-9"),
    ("ASIA access key id", re.compile(rb"ASIA[A-Z0-9]{16}"), b"A-Z0-9"),
    ("xi-api-key header", re.compile(rb"[Xx][Ii]-[Aa][Pp][Ii]-[Kk][Ee][Yy]"), b""),
    ("Bearer token", re.compile(rb"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"), b""),
    ("private key header", re.compile(rb"-----BEGIN[A-Z0-9 ]*PRIVATE KEY-----"), b""),
]


def _boundary(chars: bytes) -> re.Pattern | None:
    return re.compile(b"[" + chars + b"]") if chars else None


KEY_BOUNDARIES = [_boundary(c) for _, _, c in KEY_PATTERNS]

# Egress allowlists for step-security/harden-runner in the download job,
# observed in an audit-mode run (see docs/leaderboard-submission.md).
# github.com serves the checkout and the gitleaks release, which redirects to
# release-assets.githubusercontent.com.
BASE_ENDPOINTS = ["github.com:443", "release-assets.githubusercontent.com:443"]
SOURCE_ENDPOINTS = {
    "gs": ["storage.googleapis.com:443"],
    # Hugging Face serves small files itself and redirects LFS/Xet files to its
    # CDN; the audit run saw only us.aws.cdn.hf.co from a GitHub-hosted runner.
    "hf": ["huggingface.co:443", "us.aws.cdn.hf.co:443"],
}

MAX_LISTED = 200
USER_AGENT = "tau2-bench-upload-trajectories"


class CheckError(Exception):
    """A check failed. The message is safe to print."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


def safe_text(value: str) -> str:
    """Make an untrusted path printable on one log line."""
    return "".join(c if c.isprintable() else "?" for c in value)


def fail_list(title: str, items: list[str]) -> None:
    if not items:
        return
    lines = [f"{title} ({len(items)}):"]
    lines += [f"  - {safe_text(i)}" for i in items[:MAX_LISTED]]
    if len(items) > MAX_LISTED:
        lines.append(f"  ... and {len(items) - MAX_LISTED} more")
    raise CheckError("\n".join(lines))


def normalize_rel(value: str, what: str) -> str:
    """Validate a relative path from inputs, a listing, an archive or a checksum line."""
    if value is None or value == "":
        raise CheckError(f"{what}: empty path")
    if "\\" in value or "\x00" in value or any(not c.isprintable() for c in value):
        raise CheckError(f"{what}: {safe_text(value)!r}: path has unsafe characters")
    if value.startswith("/"):
        raise CheckError(f"{what}: {safe_text(value)!r}: absolute path")
    while value.startswith("./"):
        value = value[2:]
    parts = value.rstrip("/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise CheckError(f"{what}: {safe_text(value)!r}: path escapes or is not normal")
    return "/".join(parts)


# --------------------------------------------------------------------- validate


def parse_source(source: str) -> dict:
    m = GS_RE.match(source)
    if m:
        path = (m.group(2) or "").strip("/")
        if path:
            normalize_rel(path, "source")
        return {"kind": "gs", "bucket": m.group(1), "prefix": path}
    m = HF_RE.match(source)
    if m:
        path = (m.group(3) or "").strip("/")
        if path:
            normalize_rel(path, "source")
        for part in (m.group(1), m.group(2)):
            if part.endswith(".") or ".." in part:
                raise CheckError(
                    "source: Hugging Face org or dataset name is not valid"
                )
        return {"kind": "hf", "repo": f"{m.group(1)}/{m.group(2)}", "path": path}
    m = HTTPS_RE.match(source)
    if m:
        host = m.group(1).lower()
        if (
            host == "localhost"
            or host.endswith(".localhost")
            or host.endswith(".internal")
            or re.fullmatch(r"[0-9.]+", host)
        ):
            raise CheckError("source: https host must be a public DNS name")
        if "/../" in m.group(3) or "%2e" in source.lower() or "%2f" in source.lower():
            raise CheckError(
                "source: https path must not contain encoded or relative parts"
            )
        archive = "zip" if m.group(3).endswith(".zip") else "tar.gz"
        return {"kind": "https", "url": source, "archive": archive}
    raise CheckError(
        "source must be gs://<bucket>/<prefix>, hf://datasets/<org>/<name>[/path], "
        "or an https:// URL ending in .tar.gz, .tgz or .zip"
    )


def parse_subdir(value: str) -> str:
    value = (value or "").strip() or "trajectories"
    if value in (".", "./"):
        return "."
    value = value.strip("/")
    if not REL_PATH_RE.match(value):
        raise CheckError(
            "source_subdir must be a relative path of [A-Za-z0-9._-] parts"
        )
    return normalize_rel(value, "source_subdir")


def parse_checksums(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return ""
    if not REL_PATH_RE.match(value):
        raise CheckError(
            "checksums_file must be a relative path of [A-Za-z0-9._-] parts"
        )
    return normalize_rel(value, "checksums_file")


def cmd_validate(args: argparse.Namespace) -> None:
    if not NAME_RE.match(args.name or ""):
        raise CheckError("submission_name must match ^[a-z0-9][a-z0-9._-]{2,120}$")
    if ".." in args.name:
        raise CheckError("submission_name must not contain '..'")
    src = parse_source(args.source or "")
    subdir = parse_subdir(args.subdir)
    checksums = parse_checksums(args.checksums_file)
    layout = (args.layout or "auto").strip()
    if layout not in LAYOUTS:
        raise CheckError(f"layout must be one of {', '.join(LAYOUTS)}")
    prefix = f"submissions/{args.name}/trajectories/"
    if src["kind"] == "https":
        parsed = urllib.parse.urlsplit(src["url"])
        source_hosts = [f"{parsed.hostname}:{parsed.port or 443}"]
    else:
        source_hosts = SOURCE_ENDPOINTS[src["kind"]]
    out = {
        "kind": src["kind"],
        "source_hosts": " ".join(source_hosts),
        "endpoints": " ".join(BASE_ENDPOINTS + source_hosts),
        "subdir": subdir,
        "checksums_file": checksums,
        "layout": layout,
        "bucket": BUCKET,
        "dest_prefix": prefix,
        "dest": f"s3://{BUCKET}/{prefix}",
    }
    for key, value in out.items():
        say(f"{key}={value}")


# ------------------------------------------------------------------------ fetch


class HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise CheckError("download redirected to a non-https URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(HttpsOnlyRedirect())


def http_open(url: str, timeout: int = 120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return OPENER.open(req, timeout=timeout)


def http_json(url: str):
    for attempt in range(4):
        try:
            with http_open(url) as resp:
                return json.load(resp), resp.headers
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise CheckError(
                    f"source listing returned HTTP {e.code}; it must be public and exist"
                )
            if attempt == 3:
                raise CheckError(f"source listing failed: HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == 3:
                raise CheckError(f"source listing failed: {type(e).__name__}")
        time.sleep(2**attempt)
    raise AssertionError


def open_new_file(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    try:
        return os.open(path, flags, 0o644)
    except FileExistsError:
        raise CheckError(f"{safe_text(str(path))}: duplicate path in source")


def download_to(
    url: str, dest: Path, size: int | None, verify, limit: int | None = None
) -> int:
    fd = open_new_file(dest)
    try:
        for attempt in range(4):
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            h_md5, h_sha256, h_sha1 = hashlib.md5(), hashlib.sha256(), hashlib.sha1()
            if size is not None:
                h_sha1.update(f"blob {size}\0".encode())
            total = 0
            try:
                with http_open(url, timeout=300) as resp:
                    while chunk := resp.read(1 << 20):
                        total += len(chunk)
                        if size is not None and total > size:
                            raise CheckError(f"{dest.name}: larger than listed size")
                        if limit is not None and total > limit:
                            raise CheckError("download is larger than the size limit")
                        os.write(fd, chunk)
                        h_md5.update(chunk)
                        h_sha256.update(chunk)
                        h_sha1.update(chunk)
                if size is not None and total != size:
                    raise OSError("short read")
                verify(h_md5, h_sha256, h_sha1)
                return total
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 404) or attempt == 3:
                    raise CheckError(f"download failed with HTTP {e.code}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                if attempt == 3:
                    raise CheckError(f"download failed: {type(e).__name__}: {e}")
            time.sleep(2**attempt)
        raise AssertionError
    finally:
        os.close(fd)


def wanted(rel: str, subdir: str, checksums: str) -> bool:
    if subdir == ".":
        return True
    return rel.startswith(subdir + "/") or (checksums != "" and rel == checksums)


def check_limits(entries: list[tuple], max_bytes: int, max_files: int) -> None:
    total = sum(e[2] or 0 for e in entries)
    if len(entries) > max_files:
        raise CheckError(f"source has {len(entries)} files; limit is {max_files}")
    if total > max_bytes:
        raise CheckError(f"source has {total} bytes; limit is {max_bytes}")
    say(f"Downloading {len(entries)} files, {total} bytes")


def run_downloads(jobs, workers: int) -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job): name for name, job in jobs}
        errors = []
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
            except CheckError as e:
                errors.append(f"{futures[fut]}: {e}")
        fail_list("Downloads failed", sorted(errors))


def fetch_gs(src: dict, dest: Path, subdir: str, checksums: str, args) -> None:
    bucket, root = src["bucket"], src["prefix"]
    list_prefix = f"{root}/" if root else ""
    entries = []
    token = None
    base = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o"
    while True:
        query = {
            "prefix": list_prefix,
            "fields": "nextPageToken,items(name,size,md5Hash)",
            "maxResults": "1000",
        }
        if token:
            query["pageToken"] = token
        data, _ = http_json(f"{base}?{urllib.parse.urlencode(query)}")
        for item in data.get("items", []):
            name = item["name"]
            if name.endswith("/") and int(item.get("size", 0)) == 0:
                continue  # folder placeholder object
            rel = normalize_rel(name[len(list_prefix) :], "source object")
            if wanted(rel, subdir, checksums):
                entries.append((name, rel, int(item["size"]), item.get("md5Hash")))
        token = data.get("nextPageToken")
        if not token:
            break
    if not entries:
        raise CheckError("source has no files under the requested folder")
    check_limits(entries, args.max_bytes, args.max_files)

    def job(name, rel, size, md5):
        url = f"{base}/{urllib.parse.quote(name, safe='')}?alt=media"

        def verify(h_md5, _sha256, _sha1):
            if md5 and base64.b64encode(h_md5.digest()).decode() != md5:
                raise OSError("md5 mismatch")

        return lambda: download_to(url, dest / rel, size, verify)

    run_downloads([(e[1], job(*e)) for e in entries], args.workers)
    say(f"Downloaded {len(entries)} files")


def fetch_hf(src: dict, dest: Path, subdir: str, checksums: str, args) -> None:
    repo, root = src["repo"], src["path"]
    info, _ = http_json(f"https://huggingface.co/api/datasets/{repo}")
    revision = info.get("sha")
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise CheckError("could not resolve the dataset revision")
    say(f"Hugging Face dataset {repo} at revision {revision}")
    tree_path = "/" + urllib.parse.quote(root) if root else ""
    url = (
        f"https://huggingface.co/api/datasets/{repo}/tree/{revision}{tree_path}"
        "?recursive=true&limit=1000"
    )
    entries = []
    while url:
        data, headers = http_json(url)
        for item in data:
            if item.get("type") != "file":
                continue
            path = item["path"]
            rel = path[len(root) + 1 :] if root else path
            if root and not path.startswith(root + "/"):
                raise CheckError("listing returned a path outside the source folder")
            rel = normalize_rel(rel, "source file")
            if wanted(rel, subdir, checksums):
                lfs = item.get("lfs") or {}
                entries.append(
                    (path, rel, int(item["size"]), item.get("oid"), lfs.get("oid"))
                )
        link = headers.get("Link") or ""
        m = re.search(r'<(https://huggingface\.co/[^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    if not entries:
        raise CheckError("source has no files under the requested folder")
    check_limits(entries, args.max_bytes, args.max_files)

    def job(path, rel, size, git_oid, lfs_oid):
        url = (
            f"https://huggingface.co/datasets/{repo}/resolve/{revision}/"
            f"{urllib.parse.quote(path)}"
        )

        def verify(_md5, h_sha256, h_sha1):
            if lfs_oid:
                if h_sha256.hexdigest() != lfs_oid:
                    raise OSError("sha256 mismatch")
            elif git_oid and h_sha1.hexdigest() != git_oid:
                raise OSError("git blob hash mismatch")

        return lambda: download_to(url, dest / rel, size, verify)

    run_downloads([(e[1], job(*e)) for e in entries], args.workers)
    say(f"Downloaded {len(entries)} files")
    say(f"hf_revision={revision}")


def extract_archive(
    archive: Path, kind: str, dest: Path, max_bytes: int, max_files: int
):
    """Extract regular files and directories only, after checking every member."""
    declared = 0
    written = 0
    count = 0

    def add(size: int) -> None:
        # Early check on the sizes the archive claims; write() enforces the
        # same limit on the bytes actually extracted.
        nonlocal declared, count
        declared += size
        count += 1
        if declared > max_bytes or count > max_files:
            raise CheckError("archive is larger than the size or file-count limit")

    def write(rel: str, stream) -> None:
        nonlocal written
        fd = open_new_file(dest / rel)
        try:
            while chunk := stream.read(1 << 20):
                written += len(chunk)
                if written > max_bytes:
                    raise CheckError(
                        f"{safe_text(rel)}: archive is larger than the size limit"
                    )
                os.write(fd, chunk)
        finally:
            os.close(fd)

    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
            bad = []
            for info in infos:
                mode = (info.external_attr >> 16) & 0xFFFF
                ftype = stat.S_IFMT(mode)
                if stat.S_ISLNK(mode):
                    bad.append(f"{info.filename}: symlink in archive")
                elif info.is_dir():
                    pass
                elif ftype not in (0, stat.S_IFREG):
                    bad.append(f"{info.filename}: not a regular file in archive")
                try:
                    normalize_rel(info.filename, "archive member")
                except CheckError as e:
                    bad.append(str(e))
            fail_list("Unsafe archive members", bad)
            for info in infos:
                rel = normalize_rel(info.filename, "archive member")
                if info.is_dir():
                    (dest / rel).mkdir(parents=True, exist_ok=True)
                    continue
                add(info.file_size)
                with zf.open(info) as stream:
                    write(rel, stream)
    else:
        with tarfile.open(archive, "r:gz") as tf:
            members = tf.getmembers()
            bad = []
            for m in members:
                if m.issym() or m.islnk():
                    bad.append(f"{m.name}: link in archive")
                elif not (m.isfile() or m.isdir()):
                    bad.append(
                        f"{m.name}: device, fifo or other special file in archive"
                    )
                try:
                    if m.name not in (".", "./"):
                        normalize_rel(m.name, "archive member")
                except CheckError as e:
                    bad.append(str(e))
            fail_list("Unsafe archive members", bad)
            for m in members:
                if m.name in (".", "./"):
                    continue
                rel = normalize_rel(m.name, "archive member")
                if m.isdir():
                    (dest / rel).mkdir(parents=True, exist_ok=True)
                    continue
                add(m.size)
                stream = tf.extractfile(m)
                if stream is None:
                    raise CheckError(f"{safe_text(rel)}: cannot read archive member")
                write(rel, stream)
    say(f"Extracted {count} files, {written} bytes")


def fetch_https(src: dict, dest: Path, args) -> None:
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    archive = work / ("download.zip" if src["archive"] == "zip" else "download.tar.gz")
    say(f"Downloading {src['archive']} archive")

    def verify(*_):
        pass

    size = download_to(src["url"], archive, None, verify, limit=args.max_bytes)
    say(f"Downloaded {size} bytes")
    try:
        extract_archive(archive, src["archive"], dest, args.max_bytes, args.max_files)
    except (tarfile.TarError, zipfile.BadZipFile, EOFError) as e:
        raise CheckError(f"archive is not a valid {src['archive']}: {type(e).__name__}")
    finally:
        archive.unlink(missing_ok=True)


def cmd_fetch(args: argparse.Namespace) -> None:
    src = parse_source(args.source)
    subdir = parse_subdir(args.subdir)
    checksums = parse_checksums(args.checksums_file)
    dest = Path(args.dest)
    if dest.exists() and any(dest.iterdir()):
        raise CheckError("quarantine directory must be new and empty")
    dest.mkdir(parents=True, exist_ok=True)
    if src["kind"] == "gs":
        fetch_gs(src, dest, subdir, checksums, args)
    elif src["kind"] == "hf":
        fetch_hf(src, dest, subdir, checksums, args)
    else:
        fetch_https(src, dest, args)


# ------------------------------------------------------------------------ check


def walk(root: Path):
    """Yield (relative path, lstat result) for every entry, never following links."""
    stack = [root]
    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                path = Path(entry.path)
                st = os.lstat(path)
                yield path.relative_to(root).as_posix(), st
                if stat.S_ISDIR(st.st_mode):
                    stack.append(path)


def check_file_safety(root: Path) -> None:
    bad = []
    real_root = os.path.realpath(root)
    for rel, st in walk(root):
        try:
            rel.encode("utf-8")
        except UnicodeEncodeError:
            bad.append(f"{rel}: file name is not valid UTF-8")
            continue
        if any(not c.isprintable() for c in rel):
            bad.append(f"{rel}: file name has control characters")
        mode = st.st_mode
        if stat.S_ISLNK(mode):
            bad.append(f"{rel}: symlink")
        elif stat.S_ISDIR(mode):
            pass
        elif not stat.S_ISREG(mode):
            bad.append(f"{rel}: device, fifo, socket or other special file")
        elif st.st_nlink > 1:
            bad.append(f"{rel}: hard link ({st.st_nlink} links)")
        real = os.path.realpath(root / rel)
        if os.path.commonpath([real_root, real]) != real_root:
            bad.append(f"{rel}: path resolves outside the download directory")
    fail_list("Unsafe files", sorted(bad))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def check_checksums(root: Path, subdir: str, checksums: str, upload_files: list[str]):
    cpath = root / checksums
    st = os.lstat(cpath) if os.path.lexists(cpath) else None
    if st is None or not stat.S_ISREG(st.st_mode):
        raise CheckError(f"{checksums}: checksums file not found in source")
    base = Path(checksums).parent.as_posix()
    base = "" if base == "." else base + "/"
    listed: dict[str, str] = {}
    errors = []
    with open(cpath, "rb") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.rstrip(b"\r\n")
            if not line.strip() or line.startswith(b"#"):
                continue
            m = re.fullmatch(rb"([0-9a-fA-F]{64}) [ *](.+)", line)
            if not m:
                errors.append(f"{checksums}:{lineno}: not a sha256sum line")
                continue
            try:
                name = m.group(2).decode("utf-8")
                rel = base + normalize_rel(name, f"{checksums}:{lineno}")
            except UnicodeDecodeError:
                errors.append(f"{checksums}:{lineno}: path is not valid UTF-8")
                continue
            except CheckError as e:
                errors.append(str(e))
                continue
            if rel == checksums:
                continue  # a checksums file cannot hash itself
            if rel in listed:
                errors.append(f"{checksums}:{lineno}: {rel} listed twice")
            listed[rel] = m.group(1).decode().lower()
    fail_list("Checksums file is malformed", errors)
    if not listed:
        raise CheckError(f"{checksums}: lists no files")
    missing, mismatched = [], []
    for rel, digest in sorted(listed.items()):
        p = root / rel
        if not os.path.lexists(p) or not stat.S_ISREG(os.lstat(p).st_mode):
            missing.append(f"{rel}: listed in {checksums} but missing")
        elif sha256_file(p) != digest:
            mismatched.append(f"{rel}: sha256 does not match {checksums}")
    prefix = "" if subdir == "." else subdir + "/"
    extra = [
        f"{prefix}{f}: not listed in {checksums}"
        for f in upload_files
        if prefix + f not in listed and prefix + f != checksums
    ]
    fail_list("Checksum verification failed", missing + mismatched + extra)
    return len(listed)


def is_allowed(rel: str, checksums_rel: str | None) -> bool:
    name = rel.rsplit("/", 1)[-1]
    if checksums_rel is not None and rel == checksums_rel:
        return True
    if rel == TOP_LEVEL_README:
        return True
    if name.endswith(LABELS_SUFFIX):
        return True
    return os.path.splitext(name)[1].lower() in ALLOWED_EXTENSIONS


def dir_has_files(path: Path) -> bool:
    return any(stat.S_ISREG(st.st_mode) for _, st in walk(path))


def check_layout(upload: Path, checksums_rel: str | None) -> list[str]:
    errors, notes = [], []
    entries = sorted(os.listdir(upload))
    skip = {TOP_LEVEL_README}
    if checksums_rel is not None and "/" not in checksums_rel:
        skip.add(checksums_rel)
    entries = [e for e in entries if e not in skip]
    if not entries:
        raise CheckError("upload folder is empty")
    for name in entries:
        path = upload / name
        st = os.lstat(path)
        if stat.S_ISREG(st.st_mode):
            if os.path.splitext(name)[1].lower() not in (".json", ".jsonl"):
                errors.append(f"{name}: top-level files must be per-domain JSON files")
            elif st.st_size == 0:
                errors.append(f"{name}: empty file")
            elif not DOMAIN_TOKEN_RE.search(name) and not name.startswith(
                ("benchmark-", "execution", "results")
            ):
                notes.append(f"{name}: JSON file name has no domain name; check it")
            continue
        if not stat.S_ISDIR(st.st_mode):
            continue  # reported by the safety check
        if not dir_has_files(path):
            errors.append(f"{name}/: empty folder")
        elif DOMAIN_TOKEN_RE.search(name) or (path / "results.json").is_file():
            pass
        elif LANGUAGE_DIR_RE.match(name):
            subs = sorted(p for p in path.iterdir() if p.is_dir())
            loose = sorted(p.name for p in path.iterdir() if not p.is_dir())
            if not subs:
                errors.append(f"{name}/: language folder has no domain folders")
            for p in subs:
                if not DOMAIN_TOKEN_RE.search(p.name):
                    errors.append(f"{name}/{p.name}/: not a domain folder")
                elif not dir_has_files(p):
                    errors.append(f"{name}/{p.name}/: empty folder")
            for f in loose:
                errors.append(f"{name}/{f}: loose file in a language folder")
        else:
            errors.append(
                f"{name}/: does not look like a domain folder (no domain in its name, "
                "no results.json, not a <language>/<domain> folder)"
            )
    fail_list("Layout check failed", errors)
    return notes


def is_text(rel: str, checksums_rel: str | None) -> bool:
    if checksums_rel is not None and rel == checksums_rel:
        return True
    return os.path.splitext(rel)[1].lower() in TEXT_EXTENSIONS


def key_findings(data) -> list[tuple[int, str]]:
    """Return (offset, label) for each key-shaped match. Never returns the value."""
    found = []
    for (label, pattern, _), boundary in zip(KEY_PATTERNS, KEY_BOUNDARIES):
        for m in pattern.finditer(data):
            start, end = m.start(), m.end()
            if boundary is not None:
                before = data[start - 1 : start] if start else b""
                after = data[end : end + 1]
                if (before and boundary.match(before)) or (
                    after and boundary.match(after)
                ):
                    continue
            name = label
            if label == "sk- key" and data[start : start + 8] == b"sk-proj-":
                name = "sk-proj- key"
            found.append((start, name))
            if len(found) >= 20:
                return found
    return found


def scan_key_shapes(upload: Path, text_files: list[str]) -> None:
    findings = []
    for rel in text_files:
        path = upload / rel
        if path.stat().st_size == 0:
            continue
        with (
            open(path, "rb") as f,
            mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm,
        ):
            for offset, label in sorted(key_findings(mm)):
                line = mm[:offset].count(b"\n") + 1
                findings.append(f"{rel}:{line}: looks like a {label} (value redacted)")
    fail_list("Possible secrets found", findings)


def run_gitleaks(gitleaks: str, upload: Path, text_files: list[str]) -> None:
    """Run gitleaks on a hard-linked view that holds only the text files."""
    with tempfile.TemporaryDirectory(prefix="gitleaks-view-") as tmp:
        view = Path(tmp) / "view"
        view.mkdir()
        for rel in text_files:
            target = view / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(upload / rel, target)
            except OSError:
                shutil.copyfile(upload / rel, target)
        report = Path(tmp) / "gitleaks.json"
        proc = subprocess.run(
            [
                gitleaks,
                "detect",
                "--no-git",
                "--source",
                str(view),
                "--redact",
                "--no-banner",
                "--log-level",
                "warn",
                "--exit-code",
                "0",
                "--report-format",
                "json",
                "--report-path",
                str(report),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0:
            raise CheckError(f"gitleaks failed to run (exit {proc.returncode})")
        results = json.loads(report.read_text() or "[]") or []
        findings = []
        for r in results:
            file = r.get("File", "")
            try:
                file = Path(file).resolve().relative_to(view.resolve()).as_posix()
            except ValueError:
                pass
            findings.append(
                f"{file}:{r.get('StartLine', '?')}: gitleaks rule {r.get('RuleID', '?')} "
                "(value redacted)"
            )
        fail_list("gitleaks found possible secrets", sorted(findings))


def cmd_check(args: argparse.Namespace) -> None:
    root = Path(args.root)
    subdir = parse_subdir(args.subdir)
    checksums = parse_checksums(args.checksums_file)
    report = {"checks": [], "notes": []}

    def passed(name: str) -> None:
        report["checks"].append(name)
        say(f"PASS: {name}")

    def save() -> None:
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=2))

    try:
        check_file_safety(root)
        passed("no symlinks, hard links, special files or escaping paths")

        upload = root if subdir == "." else root / subdir
        if not os.path.lexists(upload) or not stat.S_ISDIR(os.lstat(upload).st_mode):
            raise CheckError(f"{subdir}: source_subdir is not a folder in the source")
        files = sorted(rel for rel, st in walk(upload) if stat.S_ISREG(st.st_mode))
        if not files:
            raise CheckError(f"{subdir}: has no files")
        prefix = "" if subdir == "." else subdir + "/"
        checksums_rel = None
        if checksums and checksums.startswith(prefix):
            checksums_rel = checksums[len(prefix) :]
        report["file_count"] = len(files)
        report["total_bytes"] = sum((upload / f).stat().st_size for f in files)

        if checksums:
            n = check_checksums(root, subdir, checksums, files)
            passed(f"checksums verified ({n} files in {checksums})")

        fail_list(
            "Disallowed file types (allowed: .json .jsonl .wav .mp3 .flac .ogg .opus, "
            "*_labels.txt, a top-level README.md, the checksums file)",
            [f for f in files if not is_allowed(f, checksums_rel)],
        )
        passed("file types allowed")

        report["notes"] += check_layout(upload, checksums_rel)
        passed("layout looks like per-domain folders or files")

        text_files = [f for f in files if is_text(f, checksums_rel)]
        scan_key_shapes(upload, text_files)
        passed(f"key-shape scan clean ({len(text_files)} text files)")

        if args.gitleaks:
            run_gitleaks(args.gitleaks, upload, text_files)
            passed("gitleaks scan clean")
        report["ok"] = True
    except CheckError:
        report["ok"] = False
        save()
        raise
    for note in report["notes"]:
        say(f"NOTE: {safe_text(note)}")
    say(f"Files to upload: {report['file_count']}, bytes: {report['total_bytes']}")
    save()


# ------------------------------------------------------------------------ stage


def link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copyfile(src, dest)


def cmd_stage(args: argparse.Namespace) -> None:
    """Build the upload folder from the checked files. Run only after check."""
    root = Path(args.root)
    subdir = parse_subdir(args.subdir)
    upload = root if subdir == "." else root / subdir
    layout = args.layout
    if layout not in LAYOUTS:
        raise CheckError(f"layout must be one of {', '.join(LAYOUTS)}")
    if layout == "auto":
        layout = "matrix" if (upload / MATRIX_MARKER).is_file() else "as-is"
    out = Path(args.out)
    if out.exists():
        raise CheckError("staging folder must not exist yet")
    if layout == "as-is":
        say(f"layout={layout}")
        say(f"upload_dir={upload}")
        return
    errors = []
    plan: list[tuple[Path, str]] = []
    for entry in sorted(upload.iterdir()):
        st = os.lstat(entry)
        if stat.S_ISREG(st.st_mode):
            plan.append((entry, entry.name))
        elif not stat.S_ISDIR(st.st_mode):
            errors.append(f"{entry.name}: not a file or folder")
        elif m := MATRIX_CELL_RE.match(entry.name):
            for rel, fst in walk(entry):
                if stat.S_ISREG(fst.st_mode):
                    plan.append((entry / rel, f"{m.group(1)}/{m.group(2)}/{rel}"))
        else:
            errors.append(f"{entry.name}/: not a <language>-<domain> cell folder")
    fail_list("Matrix layout check failed", errors)
    keys = [k for _, k in plan]
    if len(set(keys)) != len(keys):
        raise CheckError("matrix layout maps two files to the same S3 key")
    for src, key in plan:
        link_or_copy(src, out / key)
    cells = sorted({"/".join(k.split("/")[:2]) for k in keys if k.count("/") >= 2})
    # stdout goes to $GITHUB_OUTPUT, so the plan goes to stderr.
    print(f"Matrix cells: {', '.join(cells)}", file=sys.stderr, flush=True)
    say(f"layout={layout}")
    say(f"upload_dir={out}")


# ---------------------------------------------------------------- verify-upload


def cmd_verify_upload(args: argparse.Namespace) -> None:
    upload = Path(args.local)
    local = {rel: st.st_size for rel, st in walk(upload) if stat.S_ISREG(st.st_mode)}
    text = Path(args.listing).read_text().strip()
    data = json.loads(text) if text else {}
    remote = {}
    for obj in (data or {}).get("Contents") or []:
        key = obj["Key"]
        if not key.startswith(args.prefix):
            raise CheckError(f"listing has a key outside {args.prefix}")
        remote[key[len(args.prefix) :]] = int(obj["Size"])
    problems = []
    for rel, size in sorted(local.items()):
        if rel not in remote:
            problems.append(f"{rel}: missing in S3")
        elif remote[rel] != size:
            problems.append(f"{rel}: size {remote[rel]} in S3, {size} locally")
    problems += [
        f"{rel}: in S3 but not local" for rel in sorted(set(remote) - set(local))
    ]
    say(
        f"Local: {len(local)} files, {sum(local.values())} bytes. "
        f"S3: {len(remote)} files, {sum(remote.values())} bytes."
    )
    fail_list("Upload verification failed", problems)
    say("Upload verified: file count, keys and sizes match.")


# ---------------------------------------------------------------------- summary


def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1000
    return f"{n} B"


def cmd_summary(args: argparse.Namespace) -> None:
    report = {}
    if args.report and Path(args.report).is_file():
        report = json.loads(Path(args.report).read_text())
    dry = args.dry_run == "true"

    def code(value: str) -> str:
        return "`" + safe_text(value).replace("`", "'")[:300] + "`"

    if args.outcome == "success":
        result = "All checks passed; the upload job runs after approval"
    else:
        result = "Failed: see the job log"
    lines = [
        "## Download and check",
        "",
        f"- Result: **{result}**",
        f"- Mode: {'dry run' if dry else 'upload'}",
        f"- Source: {code(args.source)}",
        f"- Allowed source hosts: {code(args.source_hosts or 'not computed')}",
        f"- Source folder: {code(args.subdir)}",
        f"- Layout: {code(args.layout)}",
        f"- Destination: {code(args.dest)}",
    ]
    if "file_count" in report:
        lines.append(f"- Files: {report['file_count']}")
        lines.append(
            f"- Total size: {human_bytes(report['total_bytes'])} ({report['total_bytes']} bytes)"
        )
    lines += ["", "Checks passed:"]
    lines += [f"- {c}" for c in report.get("checks", [])] or ["- none"]
    if args.dest_empty == "success":
        lines.append("- destination prefix is empty")
    if args.verified == "success":
        lines.append("- uploaded file count, keys and sizes match the local copy")
    out = "\n".join(lines) + "\n"
    if args.output:
        with open(args.output, "a") as f:
            f.write(out)
    else:
        say(out)


# ------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate")
    p.add_argument("--name", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--subdir", default="")
    p.add_argument("--checksums-file", default="")
    p.add_argument("--layout", default="auto")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("fetch")
    p.add_argument("--source", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--work", required=True, help="scratch folder for archives")
    p.add_argument("--subdir", default="")
    p.add_argument("--checksums-file", default="")
    p.add_argument("--max-bytes", type=int, default=60 * 10**9)
    p.add_argument("--max-files", type=int, default=500_000)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("check")
    p.add_argument("--root", required=True)
    p.add_argument("--subdir", default="")
    p.add_argument("--checksums-file", default="")
    p.add_argument("--gitleaks", default="")
    p.add_argument("--report", default="")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("stage")
    p.add_argument("--root", required=True)
    p.add_argument("--subdir", default="")
    p.add_argument("--layout", default="auto")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_stage)

    p = sub.add_parser("verify-upload")
    p.add_argument("--local", required=True)
    p.add_argument("--listing", required=True, help="aws s3api list-objects-v2 JSON")
    p.add_argument("--prefix", required=True)
    p.set_defaults(func=cmd_verify_upload)

    p = sub.add_parser("summary")
    for name in (
        "report",
        "source",
        "subdir",
        "source-hosts",
        "layout",
        "dest",
        "dry-run",
        "outcome",
        "dest-empty",
        "verified",
        "output",
    ):
        p.add_argument(f"--{name}", default="")
    p.set_defaults(func=cmd_summary)

    args = parser.parse_args()
    try:
        args.func(args)
    except CheckError as e:
        say(f"::error::{str(e).splitlines()[0]}")
        say(f"FAILED: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
