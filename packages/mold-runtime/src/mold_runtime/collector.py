"""Automated Data Collector for Mold Data Foundry.

Supports 5 safe, open-source-friendly acquisition pipelines with zero heavy dependencies:
1. Hugging Face Hub public datasets (via Datasets Server rows API / Parquet shards)
2. Wikipedia API (Korean, English, or any language — topic search or random articles)
3. arXiv Atom API (scientific paper titles + abstracts by query/category)
4. Git repositories (local directory or shallow-cloned public repo for code LLMs)
5. Public web documentation URLs (strictly respects `robots.txt` + clean HTML text extraction)
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from mold_runtime.curator import CuratorConfig, CuratorReport, curate_documents

USER_AGENT = "MoldDataCollector/0.1 (+https://github.com/jeonjw85/Mold)"

DEFAULT_CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".rs",
        ".go",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".java",
        ".kt",
        ".swift",
        ".md",
        ".txt",
        ".toml",
        ".yaml",
        ".yml",
        ".sql",
    }
)

SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "target",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".next",
        ".mold_runs",
        ".mold_studio_runs",
    }
)


class HfDatasetPreset(BaseModel):
    id: str
    label: str
    repo_id: str
    config: str
    split: str = "train"
    text_column: str = "text"
    language: str
    description: str


HF_DATASET_PRESETS: dict[str, HfDatasetPreset] = {
    "tinystories": HfDatasetPreset(
        id="tinystories",
        label="TinyStories (EN)",
        repo_id="roneneldan/TinyStories",
        config="default",
        split="train",
        text_column="text",
        language="en",
        description="Clean synthetic short stories — gold standard for 5M–50M from-scratch LLMs",
    ),
    "fineweb-edu": HfDatasetPreset(
        id="fineweb-edu",
        label="FineWeb-Edu 10BT Sample (EN)",
        repo_id="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        split="train",
        text_column="text",
        language="en",
        description="High-quality educational web pages curated for LLM pretraining",
    ),
    "ko-wikipedia": HfDatasetPreset(
        id="ko-wikipedia",
        label="Korean Wikipedia (KO)",
        repo_id="wikimedia/wikipedia",
        config="20231101.ko",
        split="train",
        text_column="text",
        language="ko",
        description="Clean Korean Wikipedia articles (CC BY-SA)",
    ),
    "en-wikipedia": HfDatasetPreset(
        id="en-wikipedia",
        label="English Wikipedia (EN)",
        repo_id="wikimedia/wikipedia",
        config="20231101.en",
        split="train",
        text_column="text",
        language="en",
        description="Clean English Wikipedia articles (CC BY-SA)",
    ),
    "cosmopedia": HfDatasetPreset(
        id="cosmopedia",
        label="Cosmopedia 100K (EN)",
        repo_id="HuggingFaceTB/cosmopedia-100k",
        config="default",
        split="train",
        text_column="text",
        language="en",
        description="Synthetic textbooks, blog posts, and stories for small LLM pretraining",
    ),
}


class CollectRequest(BaseModel):
    source: Literal["hf_dataset", "wikipedia", "arxiv", "git_repo", "urls"]
    name: str = "collected-dataset"
    # HF Dataset options
    hf_preset: str | None = None
    hf_repo_id: str | None = None
    hf_config: str = "default"
    hf_split: str = "train"
    hf_text_column: str = "text"
    # Wikipedia options
    wiki_lang: str = "ko"
    wiki_query: str | None = None
    # arXiv options
    arxiv_query: str = "cat:cs.CL OR cat:cs.LG"
    # Git repo options
    git_target: str | None = None
    code_extensions: list[str] | None = None
    # URL crawler options
    urls: list[str] = Field(default_factory=list)
    respect_robots: bool = True
    # Shared limits & curation
    max_docs: int = Field(default=50, ge=1, le=50000)
    max_mb: float = Field(default=200.0, gt=0.0, le=2048.0)
    run_curator: bool = True
    curator_config: CuratorConfig = Field(default_factory=CuratorConfig)


class CollectResult(BaseModel):
    dataset_name: str
    source: str
    raw_docs: int
    kept_docs: int
    skipped_items: int
    total_chars: int
    dataset_path: str | None = None
    curator_report: CuratorReport | None = None
    preview_docs: list[str] = Field(default_factory=list)
    elapsed_sec: float


_RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
_WIKI_LANG_RE = re.compile(r"^[a-zA-Z0-9-]{2,16}$")
_MAX_HTTP_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap per single HTTP response


def _validate_public_url(url: str) -> None:
    """Reject non-http(s) URLs and loopback/private/link-local targets (SSRF protection)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are supported, got scheme '{parsed.scheme}'.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"URL is missing a hostname: '{url}'")
    if host == "localhost" or host.endswith((".localhost", ".local")):
        raise ValueError(f"Refusing to fetch local host: '{host}'")

    # Check literal IP addresses immediately
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            raise ValueError(f"Refusing to fetch non-public IP address: '{host}'")
        return

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise RuntimeError(f"DNS lookup failed for '{host}': {exc}") from exc
    for info in infos:
        addr = info[4][0]
        resolved_ip = ipaddress.ip_address(addr)
        if (
            resolved_ip.is_private
            or resolved_ip.is_loopback
            or resolved_ip.is_link_local
            or resolved_ip.is_multicast
            or resolved_ip.is_reserved
            or resolved_ip.is_unspecified
        ):
            raise ValueError(f"Refusing to fetch non-public address for '{host}' ({resolved_ip})")


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_SAFE_OPENER = urllib.request.build_opener(_SafeRedirectHandler())


def _http_get_bytes(url: str, timeout: float = 20.0) -> bytes:
    _validate_public_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    retries = 3
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with _SAFE_OPENER.open(req, timeout=timeout) as resp:  # noqa: S310
                return resp.read(_MAX_HTTP_BYTES)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in _RETRYABLE_HTTP_CODES and attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
                continue
            raise RuntimeError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
                continue
            raise RuntimeError(f"Network error fetching {url}: {exc}") from exc
    raise RuntimeError(f"Failed to fetch {url}: {last_exc}")


def _http_get_json(url: str, timeout: float = 20.0) -> Any:
    raw = _http_get_bytes(url, timeout=timeout)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON response from {url}: {exc}") from exc


def collect_hf_dataset(
    repo_id: str,
    config: str = "default",
    split: str = "train",
    text_column: str = "text",
    max_docs: int = 100,
    max_mb: float = 20.0,
) -> list[str]:
    """Stream rows from a public Hugging Face dataset via the Datasets Server API."""
    docs: list[str] = []
    max_bytes = int(max_mb * 1024 * 1024)
    collected_bytes = 0
    offset = 0
    page_size = 100

    while len(docs) < max_docs and collected_bytes < max_bytes:
        batch_len = min(page_size, max_docs - len(docs))
        params = urllib.parse.urlencode(
            {
                "dataset": repo_id,
                "config": config,
                "split": split,
                "offset": offset,
                "length": batch_len,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        payload = _http_get_json(url, timeout=25.0)
        rows = payload.get("rows", [])
        if not rows:
            break

        for entry in rows:
            row = entry.get("row", {})
            val = row.get(text_column) or row.get("text") or row.get("content")
            if isinstance(val, str) and val.strip():
                text = val.strip()
                docs.append(text)
                collected_bytes += len(text.encode("utf-8"))
                if len(docs) >= max_docs or collected_bytes >= max_bytes:
                    break

        offset += len(rows)
        if len(rows) < batch_len:
            break

    return docs


def collect_wikipedia(
    lang: str = "ko",
    query: str | None = None,
    max_docs: int = 30,
    max_mb: float = 10.0,
) -> list[str]:
    """Fetch clean plain-text articles from the official Wikipedia Action API."""
    clean_lang = lang.strip().lower()
    if not _WIKI_LANG_RE.match(clean_lang):
        raise ValueError(f"Invalid Wikipedia language code: '{lang}'")
    endpoint = f"https://{clean_lang}.wikipedia.org/w/api.php"
    docs: list[str] = []
    max_bytes = int(max_mb * 1024 * 1024)
    collected_bytes = 0

    titles: list[str] = []
    seen_titles: set[str] = set()
    if query and query.strip():
        sroffset = 0
        while len(titles) < max_docs:
            page_limit = min(50, max_docs - len(titles))
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": query.strip(),
                    "srlimit": page_limit,
                    "sroffset": sroffset,
                    "format": "json",
                }
            )
            data = _http_get_json(f"{endpoint}?{params}")
            hits = data.get("query", {}).get("search", [])
            if not hits:
                break
            for item in hits:
                t = item["title"]
                if t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
            next_off = data.get("continue", {}).get("sroffset")
            if next_off is None or len(hits) < page_limit:
                break
            sroffset = int(next_off)
    else:
        max_rounds = max(1, (max_docs + 19) // 20 + 2)
        for _ in range(max_rounds):
            if len(titles) >= max_docs:
                break
            # MediaWiki caps anonymous `rnlimit` safely around 20 per request
            batch_limit = min(20, max_docs - len(titles))
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "random",
                    "rnnamespace": 0,
                    "rnlimit": batch_limit,
                    "format": "json",
                }
            )
            data = _http_get_json(f"{endpoint}?{params}")
            items = data.get("query", {}).get("random", [])
            if not items:
                break
            for item in items:
                t = item["title"]
                if t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)

    # MediaWiki limits full-article `prop=extracts` to 1 page per request; fetch cleanly per title
    for title in titles[:max_docs]:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "titles": title,
                "format": "json",
            }
        )
        try:
            data = _http_get_json(f"{endpoint}?{params}")
        except (RuntimeError, ValueError):
            continue
        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            page_title = str(page.get("title", "")).strip()
            extract = str(page.get("extract", "")).strip()
            if not extract:
                continue
            doc = f"{page_title}\n\n{extract}" if page_title else extract
            docs.append(doc)
            collected_bytes += len(doc.encode("utf-8"))
            if len(docs) >= max_docs or collected_bytes >= max_bytes:
                return docs

    return docs


def collect_arxiv(
    query: str = "cat:cs.CL OR cat:cs.LG",
    max_docs: int = 30,
) -> list[str]:
    """Fetch paper titles and abstracts from the official arXiv Atom API."""
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": 0,
            "max_results": min(200, max_docs),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    raw_xml = _http_get_bytes(f"https://export.arxiv.org/api/query?{params}", timeout=25.0)
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML response from arXiv API: {exc}") from exc
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    docs: list[str] = []
    for entry in root.findall("atom:entry", ns):
        title_el = entry.find("atom:title", ns)
        summary_el = entry.find("atom:summary", ns)
        title = re.sub(r"\s+", " ", (title_el.text or "")).strip() if title_el is not None else ""
        summary = (
            re.sub(r"\s+", " ", (summary_el.text or "")).strip() if summary_el is not None else ""
        )
        if title or summary:
            docs.append(f"{title}\n\n{summary}".strip())
        if len(docs) >= max_docs:
            break
    return docs


def collect_git_repo(
    target: str,
    extensions: list[str] | None = None,
    max_docs: int = 200,
    max_mb: float = 20.0,
) -> tuple[list[str], int]:
    """Collect clean source files from a local directory or shallow-cloned Git URL."""
    allowed_ext = (
        frozenset(e if e.startswith(".") else f".{e}" for e in extensions)
        if extensions
        else DEFAULT_CODE_EXTENSIONS
    )
    max_bytes = int(max_mb * 1024 * 1024)
    local_path = Path(target)
    temp_ctx: tempfile.TemporaryDirectory[str] | None = None

    docs: list[str] = []
    skipped = 0
    collected_bytes = 0
    try:
        if local_path.is_dir():
            root = local_path.resolve()
        else:
            if target.strip().startswith("-"):
                raise ValueError(f"Invalid git target: '{target}'")
            temp_ctx = tempfile.TemporaryDirectory(prefix="mold_git_")
            root = Path(temp_ctx.name) / "repo"
            try:
                subprocess.run(
                    ["git", "clone", "--depth", "1", "--", target, str(root)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("`git` is not installed or not in PATH.") from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Timed out cloning git repository '{target}' (90s).") from exc
            except subprocess.CalledProcessError as exc:
                stderr = (exc.stderr or "").strip().splitlines()
                detail = stderr[-1] if stderr else f"exit code {exc.returncode}"
                raise RuntimeError(f"Failed to clone '{target}': {detail}") from exc

        for path in sorted(root.rglob("*")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            if path.suffix.lower() not in allowed_ext:
                skipped += 1
                continue
            try:
                size = path.stat().st_size
                if size == 0 or size > 512_000:  # skip empty or >500KB generated files
                    skipped += 1
                    continue
                content = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                skipped += 1
                continue

            rel = path.relative_to(root).as_posix()
            doc = f"# File: {rel}\n{content.strip()}"
            docs.append(doc)
            collected_bytes += len(doc.encode("utf-8"))
            if len(docs) >= max_docs or collected_bytes >= max_bytes:
                break
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return docs, skipped


class _ReadableTextExtractor(HTMLParser):
    """Lightweight HTML-to-text extractor skipping script/style/nav/header/footer tags."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "nav", "footer", "header", "svg"})
    _BLOCK_TAGS = frozenset({"p", "div", "article", "section", "h1", "h2", "h3", "h4", "li", "pre"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data.strip():
            self._parts.append(data.strip() + " ")

    def get_text(self) -> str:
        joined = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in joined.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def _robots_allowed(
    url: str, cache: dict[str, urllib.robotparser.RobotFileParser | Literal["ALLOW", "DENY"]]
) -> bool:
    """Strict RFC 9309 robots.txt check: HTTP 404 allows; 5xx/unreachable fails closed."""
    parsed = urllib.parse.urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in cache:
        rp = urllib.robotparser.RobotFileParser()
        robots_url = f"{origin}/robots.txt"
        try:
            body = _http_get_bytes(robots_url, timeout=8.0).decode("utf-8", errors="ignore")
            rp.parse(body.splitlines())
            cache[origin] = rp
        except RuntimeError as exc:
            # Per RFC 9309: 404 means no robots.txt rules exist; any other error fails closed
            cause = exc.__cause__
            if isinstance(cause, urllib.error.HTTPError) and cause.code == 404:
                cache[origin] = "ALLOW"
            else:
                cache[origin] = "DENY"
        except Exception:  # noqa: BLE001
            cache[origin] = "DENY"

    entry = cache[origin]
    if entry == "ALLOW":
        return True
    if entry == "DENY":
        return False
    return entry.can_fetch(USER_AGENT, url)


def extract_html_text(html: str) -> str:
    extractor = _ReadableTextExtractor()
    extractor.feed(html)
    return extractor.get_text()


def collect_urls(
    urls: list[str],
    respect_robots: bool = True,
    max_docs: int = 50,
    max_mb: float = 20.0,
) -> tuple[list[str], int]:
    """Fetch public web pages while strictly respecting `robots.txt` and `max_mb` cap."""
    docs: list[str] = []
    skipped = 0
    max_bytes = int(max_mb * 1024 * 1024)
    collected_bytes = 0
    robots_cache: dict[str, urllib.robotparser.RobotFileParser | Literal["ALLOW", "DENY"]] = {}

    for url in urls[:max_docs]:
        if collected_bytes >= max_bytes:
            break
        clean_url = url.strip()
        if not clean_url or not clean_url.startswith(("http://", "https://")):
            skipped += 1
            continue
        if respect_robots and not _robots_allowed(clean_url, robots_cache):
            skipped += 1
            continue
        try:
            raw = _http_get_bytes(clean_url, timeout=15.0)
            html = raw.decode("utf-8", errors="ignore")
            text = extract_html_text(html)
            if text:
                docs.append(text)
                collected_bytes += len(text.encode("utf-8"))
            else:
                skipped += 1
        except (RuntimeError, ValueError, OSError, UnicodeDecodeError):
            skipped += 1

    return docs, skipped


def run_collection(
    req: CollectRequest,
    datasets_dir: str | Path | None = None,
) -> tuple[list[str], CollectResult]:
    """Collect documents from the chosen source, optionally curate, and save as a Mold dataset."""
    t0 = time.perf_counter()
    skipped = 0

    if req.source == "hf_dataset":
        if req.hf_preset:
            if req.hf_preset not in HF_DATASET_PRESETS:
                raise KeyError(f"Unknown HF dataset preset '{req.hf_preset}'")
            preset = HF_DATASET_PRESETS[req.hf_preset]
            repo_id = preset.repo_id
            config = preset.config
            split = preset.split
            text_col = preset.text_column
        else:
            if not req.hf_repo_id:
                raise ValueError("Specify either `hf_preset` or `hf_repo_id`.")
            repo_id = req.hf_repo_id
            config = req.hf_config
            split = req.hf_split
            text_col = req.hf_text_column
        raw_docs = collect_hf_dataset(
            repo_id=repo_id,
            config=config,
            split=split,
            text_column=text_col,
            max_docs=req.max_docs,
            max_mb=req.max_mb,
        )
    elif req.source == "wikipedia":
        raw_docs = collect_wikipedia(
            lang=req.wiki_lang,
            query=req.wiki_query,
            max_docs=req.max_docs,
            max_mb=req.max_mb,
        )
    elif req.source == "arxiv":
        raw_docs = collect_arxiv(query=req.arxiv_query, max_docs=req.max_docs)
    elif req.source == "git_repo":
        if not req.git_target:
            raise ValueError("`git_target` (local directory or git URL) is required.")
        raw_docs, skipped = collect_git_repo(
            target=req.git_target,
            extensions=req.code_extensions,
            max_docs=req.max_docs,
            max_mb=req.max_mb,
        )
    elif req.source == "urls":
        raw_docs, skipped = collect_urls(
            urls=req.urls,
            respect_robots=req.respect_robots,
            max_docs=req.max_docs,
            max_mb=req.max_mb,
        )
    else:
        raise ValueError(f"Unsupported source: {req.source}")

    out_path: Path | None = None
    if datasets_dir is not None:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", req.name).strip("_") or "dataset"
        out_root = Path(datasets_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        out_path = out_root / f"{safe_name}.jsonl"

    curator_report: CuratorReport | None = None
    if req.run_curator:
        kept_docs, curator_report = curate_documents(
            raw_docs, config=req.curator_config, output_path=out_path
        )
    else:
        kept_docs = raw_docs
        if out_path is not None:
            with out_path.open("w", encoding="utf-8") as fh:
                for doc in kept_docs:
                    fh.write(json.dumps({"text": doc}, ensure_ascii=False) + "\n")

    if out_path is not None:
        meta = {
            "name": req.name,
            "source": req.source,
            "path": str(out_path.resolve()),
            "num_docs": len(kept_docs),
            "total_chars": sum(len(d) for d in kept_docs),
        }
        out_path.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    result = CollectResult(
        dataset_name=req.name,
        source=req.source,
        raw_docs=len(raw_docs),
        kept_docs=len(kept_docs),
        skipped_items=skipped,
        total_chars=sum(len(d) for d in kept_docs),
        dataset_path=str(out_path.resolve()) if out_path else None,
        curator_report=curator_report,
        preview_docs=[d[:400] for d in kept_docs[:6]],
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )
    return kept_docs, result


def list_collected_datasets(datasets_dir: str | Path) -> list[dict[str, Any]]:
    """List saved collected/curated datasets available for training."""
    root = Path(datasets_dir)
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    meta_files = sorted(root.glob("*.meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for mf in meta_files:
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
            if Path(meta["path"]).is_file():
                found.append(meta)
        except (OSError, KeyError, json.JSONDecodeError):
            continue
    return found
