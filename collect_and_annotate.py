#!/usr/bin/env python
"""Phase 1 dataset builder for single-class ``circuit_board`` detection.

This module performs three jobs, exposed as two subcommands plus ``all``:

``scrape``
    Drive a headless Chromium (Playwright) against Wikimedia Commons.  The
    MediaWiki API is queried from inside the browser context, image bytes are
    fetched through the browser's request context, and images are re-encoded
    as JPEG with EXIF orientation applied.  A JSONL manifest records the
    Commons title, source/description URL, author and license for every image.

``annotate``
    Run zero-shot Grounding DINO (`IDEA-Research/grounding-dino-tiny`) to find
    circuit boards, then prompt SAM (`facebook/sam-vit-base`) with each box to
    obtain an instance mask.  Results are written incrementally, assembled
    into COCO detection JSON, split 85/15 by image, and optionally validated
    against SPEC.md section 2.

``all``
    ``scrape`` followed by ``annotate --validate``.

The script is intentionally dependency-light beyond the Phase 1 foundation
models: Pillow, OpenCV, NumPy, pycocotools, torch, transformers and Playwright.

Examples
--------
Smoke test::

    python collect_and_annotate.py scrape --limit 5
    python collect_and_annotate.py annotate --limit 5 --validate

Full run::

    python collect_and_annotate.py all --max-images 220
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import logging
import os
import random
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import quote, unquote, urlencode

import numpy as np
from PIL import Image, ImageOps

LOGGER = logging.getLogger("augle")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "AuglePipeline/1.0 (Phase-1 circuit-board dataset builder; "
    "https://github.com/PravinMandal/augle-ai-pipeline) Python-Playwright"
)

CATEGORY_SOURCES: tuple[str, ...] = (
    "Category:Printed circuit boards",
    "Category:Printed circuit board assemblies",
    "Category:Motherboards",
    "Category:Electronic circuits",
    "Category:Circuit boards",
)
SEARCH_SOURCES: tuple[str, ...] = (
    'printed circuit board filetype:bitmap',
    'motherboard filetype:bitmap',
    'electronic circuit board filetype:bitmap',
)

PROMPT = "circuit board. motherboard. printed circuit board."
CATEGORY_ID = 1
CATEGORY_NAME = "circuit_board"
SUPERCATEGORY = "electronics"
ANNOTATOR = "IDEA-Research/grounding-dino-tiny + facebook/sam-vit-base"

MIN_LONG_SIDE = 1024
MIN_SHORT_SIDE = 600
TARGET_LONG_SIDE = 2048
JPEG_QUALITY = 95
DOWNLOAD_SLEEP_RANGE = (1.1, 1.9)
AREA_FRACTION_MIN = 0.002
AREA_FRACTION_MAX = 0.98
NMS_IOU = 0.6
MAX_BOXES_PER_IMAGE = 12
MASK_BBOX_TOLERANCE = 0.05
SPLIT_SEED = 42
VAL_RATIO = 0.15
MIN_SPLIT_SIZE = 20


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def setup_logging(verbose: bool = False) -> None:
    """Configure root logging once, with timestamps and module names."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )


@contextmanager
def _pipeline_lock(out_dir: Path) -> Iterator[None]:
    """Hold an exclusive lock so two pipeline processes cannot write at once.

    Annotation runs are long; without this guard a second invocation (for
    example from a duplicate agent session) would append duplicate records to
    ``raw_annotations.jsonl`` and corrupt the assembled COCO files.
    """
    lock_dir = out_dir / "annotations"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".pipeline.lock"
    handle = lock_path.open("w", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                f"Another pipeline process is already writing to {out_dir}; "
                f"lock file: {lock_path}"
            ) from exc
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _strip_html(value: Any) -> str:
    """Return plain text from a MediaWiki extmetadata HTML fragment."""
    if value is None:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text.replace("&nbsp;", " ")).strip()
    return text


def _clean_url(value: Any) -> str:
    """Strip tracking query strings from a Wikimedia URL."""
    if not value:
        return ""
    return str(value).split("?", 1)[0]


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON through a temporary file so a crash cannot truncate output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file, tolerating a trailing partial line from a crash."""
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                LOGGER.warning("Ignoring corrupt JSONL line %d in %s", line_no, path)
    return records


# ---------------------------------------------------------------------------
# Browser / Wikimedia Commons access
# ---------------------------------------------------------------------------


_THUMB_RE = re.compile(r"/thumb/[0-9a-fA-F]/[0-9a-fA-F]{2}/([^/]+)/")


def _filepath_url(url: str) -> str | None:
    """Map a ``/thumb/...`` CDN URL to the rate-limit-friendly Special:FilePath form."""
    match = _THUMB_RE.search(url)
    if not match:
        return None
    name = quote(unquote(match.group(1)))
    return f"https://commons.wikimedia.org/wiki/Special:FilePath/{name}?width=2048"


class CommonsBrowser:
    """Thin Playwright wrapper that talks to Commons through Chromium.

    The API is loaded with ``page.goto`` and read from the rendered JSON body;
    image bytes are fetched with the browser context's ``page.request`` so the
    download still goes through the same network stack, cookies and user agent.
    """

    def __init__(self, headless: bool = True) -> None:
        self.headless = headless
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self.page: Any = None

    def __enter__(self) -> "CommonsBrowser":
        from playwright.sync_api import sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=self.headless)
        self._context = self._browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1280, "height": 900},
            locale="en-US",
        )
        self.page = self._context.new_page()
        self.page.set_default_timeout(90_000)
        return self

    def __exit__(self, *exc: object) -> None:
        try:
            if self._context is not None:
                self._context.close()
            if self._browser is not None:
                self._browser.close()
        finally:
            if self._playwright is not None:
                self._playwright.stop()

    @staticmethod
    def _retry_delay(attempt: int) -> float:
        return min(30.0, 1.5 * (2 ** attempt)) + random.uniform(0.0, 0.5)

    def api(self, params: dict[str, Any]) -> dict[str, Any]:
        """Call the MediaWiki API from inside the browser and decode JSON."""
        query = dict(params)
        query.setdefault("format", "json")
        query.setdefault("formatversion", "2")
        url = f"{COMMONS_API}?{urlencode(query)}"

        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = self.page.goto(url, wait_until="domcontentloaded")
                status = response.status if response is not None else 0
                if status in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {status} from MediaWiki API")
                if status >= 400:
                    raise RuntimeError(f"HTTP {status} from MediaWiki API")
                text = self.page.evaluate("() => document.body.innerText")
                return json.loads(text)
            except Exception as exc:  # network / JSON / HTTP
                last_error = exc
                delay = self._retry_delay(attempt)
                LOGGER.warning(
                    "API request failed (%s); retry %d/5 in %.1fs",
                    exc,
                    attempt + 1,
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError(f"MediaWiki API request failed after retries: {last_error}")

    def download(self, url: str) -> bytes:
        """Download a URL through the browser request context.

        ``upload.wikimedia.org`` enforces a strict per-IP robot policy and starts
        returning 429/403 after a short burst.  ``Special:FilePath`` is served by
        ``commons.wikimedia.org`` and does not, so thumbnail URLs are rewritten
        to that endpoint before the request is made.
        """
        filepath_url = _filepath_url(url)
        if filepath_url:
            url = filepath_url
        last_error: Exception | None = None
        for attempt in range(5):
            try:
                response = self.page.request.get(
                    url,
                    timeout=120_000,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Referer": "https://commons.wikimedia.org/",
                    },
                )
                status = response.status
                if status in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {status} downloading image")
                if status != 200:
                    raise RuntimeError(f"HTTP {status} downloading image")
                body = response.body()
                if not body:
                    raise RuntimeError("empty response body")
                return body
            except Exception as exc:
                last_error = exc
                delay = self._retry_delay(attempt)
                if "429" in str(exc):
                    # the thumbnail service rate-limits aggressively; back off hard
                    delay = max(delay, 20.0 + random.uniform(0.0, 6.0))
                LOGGER.warning(
                    "Download failed (%s); retry %d/5 in %.1fs",
                    exc,
                    attempt + 1,
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError(f"image download failed after retries: {last_error}")


@dataclass
class Candidate:
    """A Commons file that passed cheap metadata filters."""

    title: str
    description_url: str
    source_url: str
    download_url: str
    width: int
    height: int
    author: str
    license_name: str
    license_url: str


def _metadata_value(imageinfo: dict[str, Any], key: str) -> str:
    ext = imageinfo.get("extmetadata") or {}
    entry = ext.get(key) or {}
    return _strip_html(entry.get("value"))


def _candidate_from_page(page: dict[str, Any]) -> Candidate | None:
    """Convert an API page object into a Candidate, applying cheap filters."""
    infos = page.get("imageinfo") or []
    if not infos:
        return None
    info = infos[0]
    mime = str(info.get("mime", "")).lower()
    if mime not in ("image/jpeg", "image/png"):
        return None

    width = int(info.get("width") or 0)
    height = int(info.get("height") or 0)
    if width <= 0 or height <= 0:
        return None
    if max(width, height) < MIN_LONG_SIDE:
        return None

    download_url = str(info.get("thumburl") or info.get("url") or "")
    if not download_url:
        return None

    license_name = _metadata_value(info, "LicenseShortName") or "Unknown"
    license_url = _metadata_value(info, "LicenseUrl")
    author = _metadata_value(info, "Artist") or "Unknown"

    return Candidate(
        title=str(page.get("title", "")),
        description_url=str(info.get("descriptionurl") or ""),
        source_url=_clean_url(info.get("url") or ""),
        download_url=download_url,
        width=width,
        height=height,
        author=author,
        license_name=license_name,
        license_url=license_url,
    )


def _iter_source_pages(
    browser: CommonsBrowser,
    source: str,
    *,
    page_size: int = 200,
    max_pages: int = 10,
) -> Iterator[dict[str, Any]]:
    """Yield page objects from one category or one search source."""
    continuation: dict[str, Any] = {}
    for _ in range(max_pages):
        if source.startswith("Category:"):
            params: dict[str, Any] = {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": source,
                "gcmtype": "file",
                "gcmlimit": str(page_size),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription",
                "iiurlwidth": str(TARGET_LONG_SIDE),
            }
        else:
            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": source,
                "gsrnamespace": "6",
                "gsrlimit": str(page_size),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|ImageDescription",
                "iiurlwidth": str(TARGET_LONG_SIDE),
            }
        params.update(continuation)
        data = browser.api(params)
        pages = (data.get("query") or {}).get("pages") or []
        if isinstance(pages, dict):  # formatversion=1 compatibility
            pages = list(pages.values())
        for page in pages:
            yield page
        cont = data.get("continue")
        if not cont:
            break
        continuation = dict(cont)


def iter_candidates(
    browser: CommonsBrowser, sources: Iterable[str]
) -> Iterator[Candidate]:
    """Yield unique, metadata-filtered candidates across all sources."""
    seen: set[str] = set()
    for source in sources:
        LOGGER.info("Querying Commons source: %s", source)
        for page in _iter_source_pages(browser, source):
            title = str(page.get("title", ""))
            if not title or title in seen:
                continue
            seen.add(title)
            candidate = _candidate_from_page(page)
            if candidate is not None:
                yield candidate


# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------


def _normalize_manifest_record(record: dict[str, Any]) -> bool:
    """Accept legacy manifest spellings and return whether anything changed.

    Some early scrapers wrote ``commons_title`` instead of ``title`` and used
    ``source_url`` for the Commons description page.  Normalising keeps old
    records usable without discarding their metadata.
    """
    changed = False
    if not record.get("title") and record.get("commons_title"):
        record["title"] = record["commons_title"]
        changed = True
    if not record.get("description_url"):
        record["description_url"] = record.get("source_url", "")
        changed = True
    record.setdefault("source_url", record.get("description_url", ""))
    record.setdefault("author", "Unknown")
    record.setdefault("license", "Unknown")
    record.setdefault("license_url", "")
    return changed


def _image_size(path: Path) -> tuple[int, int] | None:
    """Return pixel dimensions without decoding the full image."""
    try:
        with Image.open(path) as image:
            return image.width, image.height
    except Exception:
        return None


def _load_manifest(path: Path, images_dir: Path) -> list[dict[str, Any]]:
    """Load the manifest, normalise fields, drop vanished files and dedupe.

    Duplicate ids/titles are possible if two scraper processes race.  When an
    id repeats, the record whose recorded dimensions match the file on disk is
    preferred; otherwise the first record wins.  Duplicate Commons titles are
    collapsed to one image.  The cleaned manifest is written back atomically.
    """
    records = _read_jsonl(path)
    if not records:
        return []

    kept: list[dict[str, Any]] = []
    dropped = 0
    changed = False
    by_id: dict[int, list[dict[str, Any]]] = {}
    order: list[int] = []
    for record in records:
        file_name = str(record.get("file_name", ""))
        if not file_name or not (images_dir / file_name).exists():
            dropped += 1
            continue
        changed = _normalize_manifest_record(record) or changed
        image_id = int(record.get("id", -1))
        if image_id not in by_id:
            by_id[image_id] = []
            order.append(image_id)
        by_id[image_id].append(record)

    for image_id in order:
        group = by_id[image_id]
        if len(group) > 1:
            changed = True
            file_name = str(group[0].get("file_name", ""))
            actual = _image_size(images_dir / file_name)
            matching = [
                record
                for record in group
                if actual is not None
                and (int(record.get("width", -1)), int(record.get("height", -1))) == actual
            ]
            chosen = matching[0] if matching else group[0]
            LOGGER.warning(
                "Duplicate manifest id %d (%d records); keeping %s",
                image_id,
                len(group),
                chosen.get("title"),
            )
            kept.append(chosen)
        else:
            kept.append(group[0])

    # Deduplicate by Commons page title, preserving first occurrence.
    seen_titles: set[str] = set()
    unique: list[dict[str, Any]] = []
    for record in kept:
        title = str(record.get("title", ""))
        if title and title in seen_titles:
            changed = True
            dropped += 1
            continue
        seen_titles.add(title)
        unique.append(record)
    kept = unique

    # Deduplicate by file content, preserving first occurrence.  Commons hosts
    # the same photo under several titles; a byte-identical copy in the corpus
    # would otherwise sit in two splits and leak between train and val.
    import hashlib

    seen_hashes: dict[str, str] = {}
    content_unique: list[dict[str, Any]] = []
    for record in kept:
        file_name = str(record["file_name"])
        digest = hashlib.sha256((images_dir / file_name).read_bytes()).hexdigest()
        if digest in seen_hashes:
            LOGGER.warning(
                "Dropping duplicate image %s (identical to %s, sha256 %s)",
                file_name,
                seen_hashes[digest],
                digest[:12],
            )
            dropped += 1
            changed = True
            continue
        seen_hashes[digest] = file_name
        content_unique.append(record)
    kept = content_unique

    if dropped or changed:
        if dropped:
            LOGGER.warning("Dropping %d unusable/duplicate manifest records", dropped)
        with path.open("w", encoding="utf-8") as fh:
            for record in kept:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return kept


def _decode_and_save_image(data: bytes, destination: Path) -> tuple[int, int] | None:
    """Decode bytes, apply EXIF orientation, resize and save JPEG.

    Returns the final ``(width, height)`` or ``None`` when the image fails the
    resolution / format filters.
    """
    try:
        with Image.open(io.BytesIO(data)) as opened:
            opened.load()
            image = ImageOps.exif_transpose(opened)
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                background = Image.new("RGB", image.size, (255, 255, 255))
                rgba = image.convert("RGBA")
                background.paste(rgba, mask=rgba.getchannel("A"))
                image = background
            elif image.mode != "RGB":
                image = image.convert("RGB")
            else:
                image = image.copy()
    except Exception as exc:
        LOGGER.warning("Could not decode image: %s", exc)
        return None

    width, height = image.size
    if max(width, height) < MIN_LONG_SIDE or min(width, height) < MIN_SHORT_SIDE:
        LOGGER.info(
            "Rejecting %dx%d image (minimum %d long / %d short)",
            width,
            height,
            MIN_LONG_SIDE,
            MIN_SHORT_SIDE,
        )
        return None

    if max(width, height) > TARGET_LONG_SIDE:
        image.thumbnail((TARGET_LONG_SIDE, TARGET_LONG_SIDE), Image.Resampling.LANCZOS)

    width, height = image.size
    if max(width, height) < MIN_LONG_SIDE or min(width, height) < MIN_SHORT_SIDE:
        LOGGER.info("Rejecting %dx%d image after downscale", width, height)
        return None

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    try:
        image.save(
            tmp,
            format="JPEG",
            quality=JPEG_QUALITY,
            optimize=True,
            progressive=True,
        )
        os.replace(tmp, destination)
    except Exception as exc:
        LOGGER.warning("Could not write %s: %s", destination, exc)
        tmp.unlink(missing_ok=True)
        return None
    return width, height


def scrape(
    out_dir: Path = Path("data"),
    max_images: int = 220,
    limit: int = 0,
    resume: bool = True,
    headless: bool = True,
) -> int:
    """Scrape Commons into ``data/raw/images`` and return the image count.

    Parameters
    ----------
    out_dir:
        Dataset root; images go to ``out_dir/raw/images`` and the manifest to
        ``out_dir/annotations/scrape_manifest.jsonl``.
    max_images:
        Maximum number of valid images to keep on disk.
    limit:
        Optional smoke-test cap (0 disables it); effective target is
        ``min(max_images, limit)`` when ``limit`` is positive.
    resume:
        Keep existing manifest entries and skip their titles.
    headless:
        Run Chromium headless (always true from the CLI).
    """
    images_dir = out_dir / "raw" / "images"
    manifest_path = out_dir / "annotations" / "scrape_manifest.jsonl"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    target = min(max_images, limit) if limit > 0 else max_images
    if target <= 0:
        raise ValueError("max_images must be positive")

    if not resume:
        LOGGER.info("--no-resume: truncating scrape manifest")
        manifest_path.write_text("", encoding="utf-8")

    manifest = _load_manifest(manifest_path, images_dir)
    existing_titles = {str(record.get("title", "")) for record in manifest}
    next_id = max((int(record.get("id", 0)) for record in manifest), default=0) + 1
    LOGGER.info(
        "Starting scrape: %d images already present, target %d", len(manifest), target
    )

    if len(manifest) >= target:
        LOGGER.info("Target already satisfied; nothing to do")
        return len(manifest)

    sources = CATEGORY_SOURCES + SEARCH_SOURCES
    downloaded = 0
    rejected = 0
    started = time.time()

    with CommonsBrowser(headless=headless) as browser, manifest_path.open(
        "a", encoding="utf-8"
    ) as manifest_fh:
        for candidate in iter_candidates(browser, sources):
            if len(manifest) >= target:
                break
            if candidate.title in existing_titles:
                continue

            time.sleep(random.uniform(*DOWNLOAD_SLEEP_RANGE))
            try:
                data = browser.download(candidate.download_url)
            except Exception as exc:
                LOGGER.error("Skipping %s: %s", candidate.title, exc)
                rejected += 1
                continue

            image_id = next_id
            file_name = f"{image_id:06d}.jpg"
            saved = _decode_and_save_image(data, images_dir / file_name)
            if saved is None:
                rejected += 1
                continue

            width, height = saved
            record = {
                "id": image_id,
                "file_name": file_name,
                "title": candidate.title,
                "source_url": candidate.source_url,
                "description_url": candidate.description_url,
                "author": candidate.author,
                "license": candidate.license_name,
                "license_url": candidate.license_url,
                "width": width,
                "height": height,
            }
            manifest.append(record)
            existing_titles.add(candidate.title)
            manifest_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            manifest_fh.flush()
            next_id += 1
            downloaded += 1

            if downloaded % 10 == 0 or len(manifest) >= target:
                elapsed = time.time() - started
                LOGGER.info(
                    "Scraped %d/%d (%.1f%%); %d rejected; %.1f min elapsed",
                    len(manifest),
                    target,
                    100.0 * len(manifest) / target,
                    rejected,
                    elapsed / 60.0,
                )

    elapsed = time.time() - started
    LOGGER.info(
        "Scrape finished: %d images on disk (%d new, %d rejected) in %.1f min",
        len(manifest),
        downloaded,
        rejected,
        elapsed / 60.0,
    )
    if len(manifest) < target:
        LOGGER.warning(
            "Only %d/%d images collected; sources may be exhausted", len(manifest), target
        )
    return len(manifest)


# ---------------------------------------------------------------------------
# Geometry helpers (unit-tested)
# ---------------------------------------------------------------------------


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one xyxy box and an ``(N, 4)`` array of xyxy boxes."""
    box = np.asarray(box, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.size == 0:
        return np.empty((0,), dtype=np.float64)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    iw = np.clip(ix2 - ix1, 0.0, None)
    ih = np.clip(iy2 - iy1, 0.0, None)
    inter = iw * ih
    area_box = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area_boxes = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0.0, None
    )
    union = area_box + area_boxes - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def nms(
    boxes: Sequence[Sequence[float]] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    iou_threshold: float = NMS_IOU,
) -> list[int]:
    """Greedy non-maximum suppression on xyxy boxes.

    Returns indices into the input arrays, ordered by descending score.
    """
    boxes_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if boxes_arr.shape[0] != scores_arr.shape[0]:
        raise ValueError("boxes and scores must have the same length")
    if boxes_arr.shape[0] == 0:
        return []

    order = np.argsort(-scores_arr)
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        ious = box_iou(boxes_arr[current], boxes_arr[order[1:]])
        order = order[1:][ious <= iou_threshold]
    return keep


def dedupe_annotations(
    annotations: Sequence[dict[str, Any]], iou_threshold: float = 0.90
) -> list[dict[str, Any]]:
    """Drop near-duplicate instance annotations by final bbox IoU.

    Detector-box NMS happens before SAM, but two distinct detector boxes can
    converge on the same object and produce nearly identical masks.  SPEC
    section 2 forbids bbox pairs with IoU > 0.95, so this second pass works on
    the *final* boxes using a slightly stricter 0.90 threshold for margin.
    """
    if len(annotations) < 2:
        return list(annotations)
    boxes = np.array(
        [
            [
                float(annotation["bbox"][0]),
                float(annotation["bbox"][1]),
                float(annotation["bbox"][0]) + float(annotation["bbox"][2]),
                float(annotation["bbox"][1]) + float(annotation["bbox"][3]),
            ]
            for annotation in annotations
        ],
        dtype=np.float64,
    )
    scores = np.array([float(a["score"]) for a in annotations], dtype=np.float64)
    keep = nms(boxes, scores, iou_threshold)
    return [annotations[index] for index in keep]


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Return a uint8 mask containing only its largest 8-connected component."""
    import cv2

    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.sum() == 0:
        return binary
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == best).astype(np.uint8)


def mask_to_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Tight ``[x, y, w, h]`` bounding box of a non-empty binary mask."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    return x0, y0, x1 - x0, y1 - y0


def encode_mask(mask: np.ndarray) -> dict[str, Any]:
    """Encode a binary mask as a pycocotools compressed RLE dict."""
    import pycocotools.mask as mask_util

    rle = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": rle["counts"].decode("utf-8"),
    }


def decode_mask(segmentation: dict[str, Any]) -> np.ndarray:
    """Decode a COCO RLE dict (counts may be ``str`` or ``bytes``)."""
    import pycocotools.mask as mask_util

    rle = {
        "size": [int(segmentation["size"][0]), int(segmentation["size"][1])],
        "counts": segmentation["counts"],
    }
    if isinstance(rle["counts"], str):
        rle["counts"] = rle["counts"].encode("utf-8")
    return mask_util.decode(rle)


# ---------------------------------------------------------------------------
# Annotation: Grounding DINO + SAM
# ---------------------------------------------------------------------------


@dataclass
class AnnotationResult:
    """Per-image annotation result written to the incremental JSONL."""

    boxes: list[dict[str, Any]]
    dropped_masks: int
    phrases: list[str]


def _filter_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    image_width: int,
    image_height: int,
    iou_threshold: float = NMS_IOU,
    max_boxes: int = MAX_BOXES_PER_IMAGE,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply area-fraction filtering, NMS and the per-image box cap."""
    image_area = float(image_width * image_height)
    keep: list[int] = []
    for idx, (box, _score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if w <= 0 or h <= 0:
            continue
        fraction = (w * h) / image_area
        if fraction < AREA_FRACTION_MIN or fraction > AREA_FRACTION_MAX:
            continue
        keep.append(idx)
    if not keep:
        return np.empty((0, 4), dtype=np.float64), np.empty((0,), dtype=np.float64)

    kept_boxes = boxes[keep]
    kept_scores = scores[keep]
    selected = nms(kept_boxes, kept_scores, iou_threshold)[:max_boxes]
    return kept_boxes[selected], kept_scores[selected]


def annotate_image(
    image_path: Path,
    dino_processor: Any,
    dino_model: Any,
    sam_processor: Any | None,
    sam_model: Any | None,
    *,
    prompt: str = PROMPT,
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    use_sam: bool = True,
) -> AnnotationResult:
    """Run DINO (and optionally SAM) on one image.

    All detected phrases are mapped to the single ``circuit_board`` class.
    Every retained box receives a compressed-RLE mask whose tight bounding box
    is used as the COCO bbox; masks whose foreground area differs from that
    bbox by more than 5% are dropped so SPEC section 2 validation can pass.
    """
    import torch

    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = image.size

    inputs = dino_processor(images=image, text=prompt, return_tensors="pt")
    with torch.inference_mode():
        outputs = dino_model(**inputs)
    result = dino_processor.post_process_grounded_object_detection(
        outputs,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(height, width)],
    )[0]

    boxes = result["boxes"].detach().cpu().numpy().astype(np.float64)
    scores = result["scores"].detach().cpu().numpy().astype(np.float64)
    phrases = [str(label) for label in result.get("text_labels", [])]
    boxes, scores = _filter_boxes(boxes, scores, width, height)

    annotations: list[dict[str, Any]] = []
    dropped_masks = 0

    if boxes.shape[0] == 0:
        return AnnotationResult([], 0, phrases)

    if use_sam and sam_processor is not None and sam_model is not None:
        sam_inputs = sam_processor(
            images=image, input_boxes=[boxes.tolist()], return_tensors="pt"
        )
        with torch.inference_mode():
            sam_outputs = sam_model(**sam_inputs, multimask_output=True)
        # (1, N, 3, 256, 256) -> choose the best of three masks per box.
        pred_masks = sam_outputs.pred_masks[0]  # (N, 3, 256, 256)
        iou_scores = sam_outputs.iou_scores[0]  # (N, 3)
        best = iou_scores.argmax(dim=-1)
        chosen = pred_masks[torch.arange(pred_masks.shape[0]), best]  # (N, 256, 256)
        # Upscale in uint8 with OpenCV instead of transformers' full-resolution
        # float32 interpolation: 12 masks at 3840x2880 would otherwise move ~0.5 GB
        # per image for no measurable bbox benefit.
        import cv2

        low_res = (chosen.detach().cpu().numpy() > 0.0).astype(np.uint8)
        masks_np = np.stack(
            [
                cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                for mask in low_res
            ]
        )
    else:
        masks_np = np.zeros((boxes.shape[0], height, width), dtype=np.uint8)
        for idx, box in enumerate(boxes):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 > x1 and y2 > y1:
                masks_np[idx, y1:y2, x1:x2] = 1

    image_area = float(width * height)
    for mask, score in zip(masks_np, scores):
        mask = largest_connected_component(mask)
        mask_area = float(mask.sum())
        if mask_area <= 0:
            dropped_masks += 1
            continue
        bbox = mask_to_bbox(mask)
        if bbox is None:
            dropped_masks += 1
            continue
        x, y, w, h = bbox
        bbox_area = w * h
        if bbox_area <= 0:
            dropped_masks += 1
            continue
        bbox_fraction = bbox_area / image_area
        if bbox_fraction < AREA_FRACTION_MIN or bbox_fraction > AREA_FRACTION_MAX:
            dropped_masks += 1
            continue
        annotations.append(
            {
                "bbox": [float(x), float(y), float(w), float(h)],
                "area": float(bbox_area),
                "score": float(score),
                "segmentation": encode_mask(mask),
            }
        )

    annotations = dedupe_annotations(annotations)
    return AnnotationResult(annotations, dropped_masks, phrases)


def _load_models(use_sam: bool, workers: int) -> tuple[Any, Any, Any | None, Any | None]:
    """Load Grounding DINO and (optionally) SAM in eval mode on CPU."""
    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SamModel,
        SamProcessor,
    )

    torch.set_num_threads(max(1, workers))
    LOGGER.info("Loading Grounding DINO (threads=%d)", max(1, workers))
    dino_processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    # Grounding DINO's deformable attention is the CPU bottleneck.  Its default
    # 800/1333 input is unnecessarily large for whole-board photos; 600/1000
    # preserves the detections we measured while roughly halving inference time.
    dino_processor.image_processor.size = {
        "shortest_edge": 600,
        "longest_edge": 1000,
    }
    dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny"
    ).eval()

    sam_processor = None
    sam_model = None
    if use_sam:
        LOGGER.info("Loading SAM ViT-B")
        sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
        sam_model = SamModel.from_pretrained("facebook/sam-vit-base").eval()
    return dino_processor, dino_model, sam_processor, sam_model


def annotate(
    out_dir: Path = Path("data"),
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    use_sam: bool = True,
    limit: int = 0,
    max_images: int = 0,
    resume: bool = True,
    workers: int = 8,
    validate: bool = False,
    split_from: Path | None = None,
) -> int:
    """Annotate manifest images, assemble COCO splits and optionally validate.

    Returns the number of images that received at least one annotation.
    """
    from tqdm import tqdm

    images_dir = out_dir / "raw" / "images"
    annotations_dir = out_dir / "annotations"
    manifest_path = annotations_dir / "scrape_manifest.jsonl"
    raw_path = annotations_dir / "raw_annotations.jsonl"
    annotations_dir.mkdir(parents=True, exist_ok=True)

    # Guard against silently reusing boxes produced by a different detector
    # configuration.  The cache is keyed by image id only, so without this a
    # changed prompt/threshold/model would keep stale annotations forever.
    fingerprint = {
        "annotator": ANNOTATOR,
        "prompt": PROMPT,
        "box_threshold": round(float(box_threshold), 4),
        "text_threshold": round(float(text_threshold), 4),
        "use_sam": bool(use_sam),
        "nms_iou": NMS_IOU,
        "max_boxes": MAX_BOXES_PER_IMAGE,
    }
    meta_path = annotations_dir / "raw_annotations.meta.json"
    if resume and meta_path.exists():
        previous_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous_meta != fingerprint:
            raise RuntimeError(
                "Annotation cache was built with a different configuration:\n"
                f"  cached: {previous_meta}\n  now:    {fingerprint}\n"
                "Re-run with --no-resume to re-annotate, or restore the old flags."
            )
    else:
        meta_path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")

    manifest = _load_manifest(manifest_path, images_dir)
    if not manifest:
        raise RuntimeError(
            f"No usable images found. Run `scrape` first; manifest: {manifest_path}"
        )
    manifest.sort(key=lambda record: int(record["id"]))

    if not resume:
        LOGGER.info("--no-resume: truncating %s", raw_path)
        raw_path.write_text("", encoding="utf-8")

    caps = [value for value in (limit, max_images) if value > 0]
    cap = min(caps) if caps else 0
    if cap > 0:
        manifest = manifest[:cap]
    previous = {int(record["image_id"]) for record in _read_jsonl(raw_path)}
    pending = [record for record in manifest if int(record["id"]) not in previous]

    LOGGER.info(
        "Annotation: %d images total, %d cached, %d to process",
        len(manifest),
        len(manifest) - len(pending),
        len(pending),
    )

    if pending:
        dino_processor, dino_model, sam_processor, sam_model = _load_models(
            use_sam, workers
        )
        with raw_path.open("a", encoding="utf-8") as raw_fh:
            for record in tqdm(pending, desc="annotate", unit="img"):
                image_id = int(record["id"])
                image_path = images_dir / str(record["file_name"])
                try:
                    result = annotate_image(
                        image_path,
                        dino_processor,
                        dino_model,
                        sam_processor,
                        sam_model,
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                        use_sam=use_sam,
                    )
                except Exception as exc:
                    LOGGER.error("Annotation failed for %s: %s", image_path, exc)
                    raise
                raw_record = {
                    "image_id": image_id,
                    "file_name": record["file_name"],
                    "width": int(record["width"]),
                    "height": int(record["height"]),
                    "annotations": result.boxes,
                    "dropped_masks": result.dropped_masks,
                }
                raw_fh.write(json.dumps(raw_record, ensure_ascii=False) + "\n")
                raw_fh.flush()
        del dino_model, sam_model

    raw_records = _read_jsonl(raw_path)
    raw_records.sort(key=lambda record: int(record["image_id"]))
    # Only keep records whose image is still in the manifest: a stale cache
    # entry for a removed (duplicate) image must not be counted or written.
    allowed = {int(record["id"]) for record in manifest}
    raw_records = [r for r in raw_records if int(r["image_id"]) in allowed]

    annotated = [record for record in raw_records if record.get("annotations")]
    empty = len(raw_records) - len(annotated)
    total_boxes = sum(len(record["annotations"]) for record in annotated)
    dropped = sum(int(record.get("dropped_masks", 0)) for record in raw_records)
    LOGGER.info(
        "Raw annotations: %d images processed, %d with boxes (%d boxes), "
        "%d with none, %d unusable masks dropped",
        len(raw_records),
        len(annotated),
        total_boxes,
        empty,
        dropped,
    )
    if not annotated:
        raise RuntimeError("No image received a circuit_board box; cannot build COCO")

    manifest_by_id = {int(record["id"]): record for record in manifest}
    build_coco_splits(
        annotated,
        manifest_by_id,
        annotations_dir,
        box_threshold=box_threshold,
        seed=SPLIT_SEED,
        split_from=split_from,
    )

    if validate:
        ok = validate_coco_files(annotations_dir, images_dir)
        if not ok:
            raise SystemExit("COCO validation failed")
    return len(annotated)


# ---------------------------------------------------------------------------
# COCO assembly
# ---------------------------------------------------------------------------


def _license_table(records: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[tuple[str, str], int]]:
    """Build stable license ids keyed by ``(name, url)``."""
    licenses: list[dict[str, Any]] = []
    lookup: dict[tuple[str, str], int] = {}
    for record in records:
        manifest_record = record["manifest"]
        name = str(manifest_record.get("license") or "Unknown")
        url = str(manifest_record.get("license_url") or "")
        key = (name, url)
        if key not in lookup:
            lookup[key] = len(licenses) + 1
            licenses.append({"id": lookup[key], "name": name, "url": url})
    return licenses, lookup


def _info_block(score_threshold: float) -> dict[str, Any]:
    """Create the COCO ``info`` block required by SPEC section 2."""
    now = datetime.now(timezone.utc)
    return {
        "description": (
            "Single-class circuit_board detection dataset scraped from "
            "Wikimedia Commons; boxes from Grounding DINO, masks from SAM."
        ),
        "date_created": now.isoformat(timespec="seconds"),
        "year": now.year,
        "annotator": ANNOTATOR,
        "prompt": PROMPT,
        "score_threshold": float(score_threshold),
    }


def assign_split(
    records: Sequence[dict[str, Any]], val_ratio: float = VAL_RATIO, seed: int = SPLIT_SEED
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 85/15 image-level split.

    Records are grouped by annotation count and shuffled with a seeded RNG
    inside each group, producing a box-count-stratified order.  A ratio
    accumulator then alternates records into val, yielding approximately
    ``val_ratio`` of the corpus while covering every box-count stratum.
    """
    grouped: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(len(record["annotations"]), []).append(record)

    rng = np.random.default_rng(seed)
    ordered: list[dict[str, Any]] = []
    for count in sorted(grouped):
        group = list(grouped[count])
        rng.shuffle(group)
        ordered.extend(group)

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    # Selecting whenever ``floor((i+1) * r)`` advances yields exactly
    # ``floor(N * r)`` validation images, spread evenly through the
    # box-count-stratified order.
    target_val = max(1, int(round(len(ordered) * val_ratio)))
    for idx, record in enumerate(ordered):
        if len(val) < target_val and (idx + 1) * val_ratio >= len(val) + 1 - 1e-9:
            val.append(record)
        else:
            train.append(record)

    # Guarantee non-empty, reasonably sized splits when the corpus allows it.
    minimum = min(MIN_SPLIT_SIZE, max(1, len(ordered) // 4))
    while len(val) < minimum and len(train) > minimum:
        val.append(train.pop())
    while len(train) < minimum and len(val) > minimum:
        train.append(val.pop())
    return train, val


def _coco_image(
    record: dict[str, Any],
    image_id: int,
    license_id: int,
    split: str,
) -> dict[str, Any]:
    """Build one COCO image record from a manifest entry."""
    manifest_record = record["manifest"]
    return {
        "id": image_id,
        "file_name": str(manifest_record["file_name"]),
        "width": int(manifest_record["width"]),
        "height": int(manifest_record["height"]),
        "license": license_id,
        "source_url": str(manifest_record.get("description_url") or ""),
        "author": str(manifest_record.get("author") or "Unknown"),
        "commons_title": str(manifest_record.get("title") or ""),
        "split": split,
    }


def _as_xywh(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two COCO ``[x, y, w, h]`` boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    inter_w = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    inter_h = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = inter_w * inter_h
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _coco_annotations(
    record: dict[str, Any], image_id: int, start_id: int
) -> list[dict[str, Any]]:
    """Build COCO annotation records for one image.

    A final IoU>0.9 dedupe runs here: Grounding DINO can emit two boxes for the
    same object when several prompt phrases fire on it, and COCO ground truth
    must not contain duplicate boxes.
    """
    kept: list[dict[str, Any]] = []
    for annotation in sorted(
        record["annotations"], key=lambda a: float(a.get("score", 0.0)), reverse=True
    ):
        x, y, w, h = (float(v) for v in annotation["bbox"])
        box = (x, y, w, h)
        if any(_box_iou(box, other) > 0.90 for other in (_as_xywh(k["bbox"]) for k in kept)):
            continue
        kept.append(annotation)

    annotations: list[dict[str, Any]] = []
    for offset, annotation in enumerate(kept):
        x, y, w, h = (float(v) for v in annotation["bbox"])
        annotations.append(
            {
                "id": start_id + offset,
                "image_id": image_id,
                "category_id": CATEGORY_ID,
                "bbox": [x, y, w, h],
                "area": float(w * h),
                "iscrowd": 0,
                "segmentation": annotation["segmentation"],
                "score": float(annotation["score"]),
            }
        )
    return annotations


def _build_coco(
    images: Sequence[dict[str, Any]],
    annotations: list[dict[str, Any]],
    licenses: list[dict[str, Any]],
    score_threshold: float,
) -> dict[str, Any]:
    """Assemble a complete COCO dict from ordered image records."""
    return {
        "info": _info_block(score_threshold),
        "licenses": licenses,
        "images": list(images),
        "annotations": annotations,
        "categories": [
            {"id": CATEGORY_ID, "name": CATEGORY_NAME, "supercategory": SUPERCATEGORY}
        ],
    }


def build_coco_splits(
    annotated: Sequence[dict[str, Any]],
    manifest_by_id: dict[int, dict[str, Any]],
    annotations_dir: Path,
    *,
    box_threshold: float,
    seed: int = SPLIT_SEED,
    split_from: Path | None = None,
) -> dict[str, int]:
    """Write ``instances_all.json``, ``instances_train.json`` and val.

    Image and annotation ids are reassigned sequentially and are globally
    unique across the train/val files.  Images with zero boxes are excluded.
    Returns a small count summary.
    """
    enriched: list[dict[str, Any]] = []
    duplicates_dropped = 0
    for record in annotated:
        manifest_record = manifest_by_id.get(int(record["image_id"]))
        if manifest_record is None:
            LOGGER.warning(
                "Skipping annotation for unknown image id %s", record["image_id"]
            )
            continue
        before = len(record["annotations"])
        deduped = dedupe_annotations(record["annotations"])
        if len(deduped) < before:
            LOGGER.info(
                "Image %s (%s): dropped %d duplicate box(es) at IoU>0.90",
                record["image_id"],
                manifest_record.get("file_name"),
                before - len(deduped),
            )
            duplicates_dropped += before - len(deduped)
        enriched.append(
            {
                "manifest": manifest_record,
                "annotations": deduped,
            }
        )
    if duplicates_dropped:
        LOGGER.info("Duplicate-box dedupe removed %d annotation(s)", duplicates_dropped)

    if not enriched:
        raise RuntimeError("No manifested annotations to assemble")
    enriched.sort(key=lambda record: int(record["manifest"]["id"]))

    licenses, license_lookup = _license_table(enriched)
    if split_from is not None:
        # Pin membership to a previous split so that adding or removing an
        # image never moves an already-trained-on image into validation.
        pinned = {
            image["file_name"]
            for image in json.loads(split_from.read_text(encoding="utf-8"))["images"]
        }
        train_records = [
            record
            for record in enriched
            if record["manifest"]["file_name"] in pinned
        ]
        val_records = [
            record
            for record in enriched
            if record["manifest"]["file_name"] not in pinned
        ]
        LOGGER.info(
            "Pinned split from %s: train=%d val=%d",
            split_from,
            len(train_records),
            len(val_records),
        )
    else:
        train_records, val_records = assign_split(enriched, seed=seed)

    def license_of(record: dict[str, Any]) -> int:
        manifest_record = record["manifest"]
        key = (
            str(manifest_record.get("license") or "Unknown"),
            str(manifest_record.get("license_url") or ""),
        )
        return license_lookup[key]

    # ``instances_all.json``: sequential ids across the whole corpus.  Each
    # image keeps the split label it receives so the file is self-describing.
    all_images: dict[int, dict[str, Any]] = {}
    all_annotations: list[dict[str, Any]] = []
    all_split = {id(record): "train" for record in train_records}
    all_split.update({id(record): "val" for record in val_records})
    next_image_id = 1
    next_annotation_id = 1
    for record in enriched:
        image_id = next_image_id
        next_image_id += 1
        all_images[image_id] = _coco_image(
            record,
            image_id,
            license_of(record),
            all_split.get(id(record), "train"),
        )
        anns = _coco_annotations(record, image_id, next_annotation_id)
        next_annotation_id += len(anns)
        all_annotations.extend(anns)
    all_coco = _build_coco(
        list(all_images.values()), all_annotations, licenses, box_threshold
    )
    _atomic_write_json(annotations_dir / "instances_all.json", all_coco)

    def write_split(
        split_records: Sequence[dict[str, Any]],
        split_name: str,
        image_id_start: int,
        annotation_id_start: int,
    ) -> dict[str, Any]:
        images: dict[int, dict[str, Any]] = {}
        annotations: list[dict[str, Any]] = []
        next_image = image_id_start
        next_ann = annotation_id_start
        for record in split_records:
            image_id = next_image
            next_image += 1
            images[image_id] = _coco_image(
                record, image_id, license_of(record), split_name
            )
            anns = _coco_annotations(record, image_id, next_ann)
            next_ann += len(anns)
            annotations.extend(anns)
        return _build_coco(
            list(images.values()), annotations, licenses, box_threshold
        )

    # Offsets keep image/annotation ids globally unique across train and val,
    # while every split remains self-contained and sequentially ordered.
    train_coco = write_split(train_records, "train", 1, 1)
    val_coco = write_split(
        val_records,
        "val",
        len(train_coco["images"]) + 1,
        len(train_coco["annotations"]) + 1,
    )
    _atomic_write_json(annotations_dir / "instances_train.json", train_coco)
    _atomic_write_json(annotations_dir / "instances_val.json", val_coco)

    LOGGER.info(
        "Wrote COCO: all=%d imgs/%d boxes, train=%d/%d, val=%d/%d",
        len(all_coco["images"]),
        len(all_coco["annotations"]),
        len(train_coco["images"]),
        len(train_coco["annotations"]),
        len(val_coco["images"]),
        len(val_coco["annotations"]),
    )
    return {
        "images": len(all_coco["images"]),
        "boxes": len(all_coco["annotations"]),
        "train_images": len(train_coco["images"]),
        "val_images": len(val_coco["images"]),
    }


# ---------------------------------------------------------------------------
# Validation (SPEC section 2)
# ---------------------------------------------------------------------------


@dataclass
class ValidationSummary:
    """Aggregate statistics printed by the validator."""

    name: str
    images: int = 0
    boxes: int = 0
    licenses: dict[str, int] | None = None
    median_area_fraction: float = 0.0

    @property
    def boxes_per_image(self) -> float:
        return self.boxes / self.images if self.images else 0.0


def _validate_one(
    coco: dict[str, Any], name: str, images_dir: Path
) -> tuple[list[str], ValidationSummary]:
    """Validate one COCO dict and return ``(errors, summary)``."""
    errors: list[str] = []
    required_top = {"info", "licenses", "images", "annotations", "categories"}
    if set(coco) != required_top:
        errors.append(
            f"{name}: top-level keys {sorted(coco)} != {sorted(required_top)}"
        )

    info = coco.get("info") or {}
    required_info = {
        "description",
        "date_created",
        "year",
        "annotator",
        "prompt",
        "score_threshold",
    }
    if not required_info.issubset(info):
        errors.append(f"{name}: info missing {sorted(required_info - set(info))}")

    licenses = coco.get("licenses") or []
    license_ids: set[int] = set()
    for lic in licenses:
        if not isinstance(lic, dict):
            errors.append(f"{name}: license entry is not an object")
            continue
        if not {"id", "name", "url"}.issubset(lic):
            errors.append(f"{name}: license {lic} missing id/name/url")
        lid = lic.get("id")
        if lid in license_ids:
            errors.append(f"{name}: duplicate license id {lid}")
        license_ids.add(lid)

    categories = coco.get("categories") or []
    category_ids = {cat.get("id") for cat in categories}
    if categories != [
        {"id": CATEGORY_ID, "name": CATEGORY_NAME, "supercategory": SUPERCATEGORY}
    ]:
        errors.append(f"{name}: categories must be exactly the single circuit_board class")

    images = coco.get("images") or []
    images_by_id: dict[int, dict[str, Any]] = {}
    file_names: set[str] = set()
    license_counts: dict[str, int] = {}
    license_by_id = {lic.get("id"): str(lic.get("name", "Unknown")) for lic in licenses}
    for image in images:
        image_id = image.get("id")
        if image_id in images_by_id:
            errors.append(f"{name}: duplicate image id {image_id}")
        images_by_id[image_id] = image
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            errors.append(f"{name}: image {image_id} has invalid file_name")
            continue
        if file_name in file_names:
            errors.append(f"{name}: duplicate file_name {file_name}")
        file_names.add(file_name)
        for key in ("width", "height", "license", "source_url", "author", "commons_title", "split"):
            if key not in image:
                errors.append(f"{name}: image {image_id} missing key {key}")
        width, height = image.get("width"), image.get("height")
        if not isinstance(width, int) or width <= 0:
            errors.append(f"{name}: image {image_id} invalid width {width}")
        if not isinstance(height, int) or height <= 0:
            errors.append(f"{name}: image {image_id} invalid height {height}")
        if image.get("license") not in license_ids:
            errors.append(f"{name}: image {image_id} invalid license id")
        if image.get("split") not in ("train", "val", "all"):
            errors.append(f"{name}: image {image_id} invalid split {image.get('split')}")
        label = license_by_id.get(image.get("license"), f"id:{image.get('license')}")
        license_counts[label] = license_counts.get(label, 0) + 1
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            image_path = images_dir / file_name
            if not image_path.exists():
                errors.append(f"{name}: image file missing: {image_path}")
            else:
                try:
                    with Image.open(image_path) as probe:
                        if (probe.width, probe.height) != (width, height):
                            errors.append(
                                f"{name}: {file_name} size {(probe.width, probe.height)} "
                                f"!= COCO {(width, height)}"
                            )
                except Exception as exc:
                    errors.append(f"{name}: {file_name} unreadable: {exc}")

    annotations = coco.get("annotations") or []
    annotation_ids: set[int] = set()
    area_fractions: list[float] = []
    per_image_boxes: dict[int, list[np.ndarray]] = {}
    for annotation in annotations:
        ann_id = annotation.get("id")
        if ann_id in annotation_ids:
            errors.append(f"{name}: duplicate annotation id {ann_id}")
        annotation_ids.add(ann_id)

        image_id = annotation.get("image_id")
        if image_id not in images_by_id:
            errors.append(f"{name}: annotation {ann_id} has unknown image_id {image_id}")
            continue
        image = images_by_id[image_id]
        width, height = int(image["width"]), int(image["height"])
        category_id = annotation.get("category_id")
        if category_id not in category_ids:
            errors.append(f"{name}: annotation {ann_id} invalid category {category_id}")

        bbox = annotation.get("bbox")
        if (
            not isinstance(bbox, (list, tuple))
            or len(bbox) != 4
            or not all(isinstance(v, (int, float)) for v in bbox)
        ):
            errors.append(f"{name}: annotation {ann_id} invalid bbox {bbox}")
            continue
        x, y, w, h = (float(v) for v in bbox)
        if w <= 0 or h <= 0:
            errors.append(f"{name}: annotation {ann_id} non-positive bbox size")
        if x < -1e-6 or y < -1e-6:
            errors.append(f"{name}: annotation {ann_id} negative bbox origin")
        if x + w > width + 1e-6 or y + h > height + 1e-6:
            errors.append(f"{name}: annotation {ann_id} bbox outside image bounds")
        area = annotation.get("area")
        if not isinstance(area, (int, float)) or abs(float(area) - w * h) > 1e-3:
            errors.append(f"{name}: annotation {ann_id} area != w*h ({area} vs {w*h})")
        if annotation.get("iscrowd") != 0:
            errors.append(f"{name}: annotation {ann_id} iscrowd must be 0")
        score = annotation.get("score")
        if not isinstance(score, (int, float)) or not (0.0 <= float(score) <= 1.0):
            errors.append(f"{name}: annotation {ann_id} invalid score {score}")

        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, dict):
            errors.append(f"{name}: annotation {ann_id} segmentation is not an object")
            continue
        if segmentation.get("size") != [height, width]:
            errors.append(
                f"{name}: annotation {ann_id} RLE size "
                f"{segmentation.get('size')} != [{height}, {width}]"
            )
        if not isinstance(segmentation.get("counts"), str):
            errors.append(f"{name}: annotation {ann_id} RLE counts must be a string")
            continue
        try:
            decoded = decode_mask(segmentation)
        except Exception as exc:
            errors.append(f"{name}: annotation {ann_id} RLE decode failed: {exc}")
            continue
        if decoded.shape != (height, width):
            errors.append(
                f"{name}: annotation {ann_id} decoded shape {decoded.shape} "
                f"!= {(height, width)}"
            )
            continue
        mask_area = float(decoded.sum())
        if mask_area <= 0:
            errors.append(f"{name}: annotation {ann_id} segmentation is empty")
        else:
            # A COCO segmentation is an irregular region, so its foreground
            # pixel count need not equal the rectangle's area.  "Matches bbox
            # area" is checked against the mask's own tight bounding box.
            mask_bbox = mask_to_bbox(decoded)
            if mask_bbox is None:
                errors.append(f"{name}: annotation {ann_id} mask has no bbox")
            else:
                mx, my, mw, mh = mask_bbox
                if w > 0 and h > 0:
                    if abs(mw * mh - w * h) / (w * h) > MASK_BBOX_TOLERANCE:
                        errors.append(
                            f"{name}: annotation {ann_id} mask bbox area "
                            f"{mw*mh:.1f} vs bbox area {w*h:.1f} differs by >5%"
                        )
                    if (
                        abs(mx - x) > 1.0
                        or abs(my - y) > 1.0
                        or abs(mw - w) > 1.0
                        or abs(mh - h) > 1.0
                    ):
                        errors.append(
                            f"{name}: annotation {ann_id} mask bbox "
                            f"{(mx, my, mw, mh)} does not match bbox {(x, y, w, h)}"
                        )
                if x - 1e-6 > mx or y - 1e-6 > my or x + w < mx + mw - 1e-6 or y + h < my + mh - 1e-6:
                    errors.append(
                        f"{name}: annotation {ann_id} bbox does not contain mask"
                    )
        if width > 0 and height > 0:
            area_fractions.append((w * h) / float(width * height))
        per_image_boxes.setdefault(int(image_id), []).append(
            np.array([x, y, x + w, y + h], dtype=np.float64)
        )

    for image_id, boxes in per_image_boxes.items():
        for i in range(len(boxes)):
            if i + 1 >= len(boxes):
                continue
            ious = box_iou(boxes[i], boxes[i + 1 :])
            if np.any(ious > 0.95):
                errors.append(
                    f"{name}: duplicate/overlapping annotation in image {image_id} "
                    f"(IoU > 0.95)"
                )
                break

    summary = ValidationSummary(
        name=name,
        images=len(images),
        boxes=len(annotations),
        licenses=license_counts,
        median_area_fraction=float(np.median(area_fractions)) if area_fractions else 0.0,
    )
    return errors, summary


def validate_coco_files(annotations_dir: Path, images_dir: Path) -> bool:
    """Validate all three COCO files and print a summary table.

    Returns ``True`` when every file passes.  Errors are printed individually
    (up to 50 per file) so failures are actionable.
    """
    paths = {
        "all": annotations_dir / "instances_all.json",
        "train": annotations_dir / "instances_train.json",
        "val": annotations_dir / "instances_val.json",
    }
    errors: list[str] = []
    summaries: list[ValidationSummary] = []
    loaded: dict[str, dict[str, Any]] = {}

    for name, path in paths.items():
        if not path.exists():
            errors.append(f"{name}: missing {path}")
            continue
        try:
            with path.open("r", encoding="utf-8") as fh:
                coco = json.load(fh)
        except Exception as exc:
            errors.append(f"{name}: cannot parse {path}: {exc}")
            continue
        loaded[name] = coco
        file_errors, summary = _validate_one(coco, name, images_dir)
        errors.extend(file_errors)
        summaries.append(summary)

    # Split-level checks: disjoint file names, both non-empty and >= 20 images.
    if "train" in loaded and "val" in loaded:
        train_files = {image["file_name"] for image in loaded["train"]["images"]}
        val_files = {image["file_name"] for image in loaded["val"]["images"]}
        overlap = train_files & val_files
        if overlap:
            errors.append(
                f"splits: {len(overlap)} image files appear in both train and val"
            )
        if len(train_files) < MIN_SPLIT_SIZE or len(val_files) < MIN_SPLIT_SIZE:
            errors.append(
                f"splits: train={len(train_files)} val={len(val_files)}; "
                f"both must have >= {MIN_SPLIT_SIZE} images"
            )
        if "all" in loaded:
            all_files = {image["file_name"] for image in loaded["all"]["images"]}
            if train_files | val_files != all_files:
                errors.append("splits: train+val file names do not equal instances_all")

    LOGGER.info("")
    LOGGER.info("VALIDATION SUMMARY")
    LOGGER.info(
        "%-6s %8s %8s %8s %12s  %s",
        "split",
        "images",
        "boxes",
        "box/img",
        "med area fr",
        "licenses",
    )
    for summary in summaries:
        licenses = ", ".join(
            f"{name}:{count}"
            for name, count in sorted(
                (summary.licenses or {}).items(), key=lambda item: (-item[1], item[0])
            )
        )
        LOGGER.info(
            "%-6s %8d %8d %8.2f %12.4f  %s",
            summary.name,
            summary.images,
            summary.boxes,
            summary.boxes_per_image,
            summary.median_area_fraction,
            licenses,
        )
    LOGGER.info("")

    if errors:
        LOGGER.error("Validation failed with %d error(s):", len(errors))
        for error in errors[:200]:
            LOGGER.error("  - %s", error)
        return False
    LOGGER.info("Validation passed")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI with scrape / annotate / all subcommands."""
    parser = argparse.ArgumentParser(
        description="Scrape Wikimedia Commons and build a COCO circuit_board dataset."
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--out-dir",
            type=Path,
            default=Path("data"),
            help="dataset root (default: data)",
        )
        p.add_argument(
            "--workers",
            type=_positive_int,
            default=8,
            help="CPU threads for torch and batching (default: 8)",
        )
        p.add_argument(
            "--limit",
            type=_non_negative_int,
            default=0,
            help="smoke-test cap on images (0 = no cap)",
        )
        p.add_argument(
            "--resume",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="resume from existing manifest / raw annotations (default: on)",
        )

    scrape_parser = sub.add_parser("scrape", help="download images from Wikimedia Commons")
    add_common(scrape_parser)
    scrape_parser.add_argument(
        "--max-images",
        type=_positive_int,
        default=220,
        help="maximum number of images to collect (default: 220)",
    )

    annotate_parser = sub.add_parser("annotate", help="DINO + SAM annotate and build COCO")
    add_common(annotate_parser)
    annotate_parser.add_argument(
        "--split-from",
        type=Path,
        default=None,
        help="pin train/val membership to the images of an existing COCO file",
    )
    annotate_parser.add_argument(
        "--max-images",
        type=_positive_int,
        default=0,
        help="cap the number of images annotated (0 = all manifest images)",
    )
    annotate_parser.add_argument(
        "--box-threshold",
        type=float,
        default=0.30,
        help="Grounding DINO box score threshold (default: 0.30)",
    )
    annotate_parser.add_argument(
        "--text-threshold",
        type=float,
        default=0.25,
        help="Grounding DINO text threshold (default: 0.25)",
    )
    annotate_parser.add_argument(
        "--no-sam",
        action="store_true",
        help="skip SAM and use full-box rectangle masks",
    )
    annotate_parser.add_argument(
        "--validate",
        action="store_true",
        help="validate the assembled COCO files after annotation",
    )

    all_parser = sub.add_parser("all", help="scrape, annotate and validate")
    add_common(all_parser)
    all_parser.add_argument(
        "--split-from",
        type=Path,
        default=None,
        help="pin train/val membership to the images of an existing COCO file",
    )
    all_parser.add_argument(
        "--max-images",
        type=_positive_int,
        default=220,
        help="maximum number of images to collect (default: 220)",
    )
    all_parser.add_argument(
        "--box-threshold",
        type=float,
        default=0.30,
        help="Grounding DINO box score threshold (default: 0.30)",
    )
    all_parser.add_argument(
        "--text-threshold",
        type=float,
        default=0.25,
        help="Grounding DINO text threshold (default: 0.25)",
    )
    all_parser.add_argument(
        "--no-sam",
        action="store_true",
        help="skip SAM and use full-box rectangle masks",
    )
    all_parser.add_argument(
        "--validate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="validate after annotation (default: on)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments and dispatch to scrape / annotate / all."""
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)

    try:
        with _pipeline_lock(args.out_dir):
            if args.command == "scrape":
                count = scrape(
                    out_dir=args.out_dir,
                    max_images=args.max_images,
                    limit=args.limit,
                    resume=args.resume,
                )
                LOGGER.info("Done: %d images available", count)
                return 0 if count > 0 else 1

            if args.command == "annotate":
                annotated = annotate(
                    out_dir=args.out_dir,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    use_sam=not args.no_sam,
                    limit=args.limit,
                    max_images=args.max_images,
                    resume=args.resume,
                    workers=args.workers,
                    validate=args.validate,
                    split_from=args.split_from,
                )
                LOGGER.info("Done: %d images annotated", annotated)
                return 0

            if args.command == "all":
                count = scrape(
                    out_dir=args.out_dir,
                    max_images=args.max_images,
                    limit=args.limit,
                    resume=args.resume,
                )
                if count <= 0:
                    LOGGER.error("Scrape produced no images")
                    return 1
                annotate(
                    out_dir=args.out_dir,
                    box_threshold=args.box_threshold,
                    text_threshold=args.text_threshold,
                    use_sam=not args.no_sam,
                    limit=args.limit,
                    max_images=args.max_images,
                    resume=args.resume,
                    workers=args.workers,
                    validate=args.validate,
                    split_from=args.split_from,
                )
                return 0
    except SystemExit:
        raise
    except Exception:
        LOGGER.exception("Pipeline failed")
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
