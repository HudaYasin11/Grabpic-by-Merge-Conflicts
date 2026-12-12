"""Google Drive public folder/file importer with video filtering, sorting, and SSRF guards."""
import re
from collections import deque
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import Iterator, Literal
from urllib.parse import parse_qs, urlparse

import httpx

ALLOWED_DRIVE_HOSTS = {"drive.google.com", "docs.google.com", "drive.usercontent.google.com"}
ALLOWED_REDIRECT_SUFFIXES = (".google.com", ".googleusercontent.com")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".zip"}
VIDEO_EXTS = {
    ".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".wmv", ".flv", ".3gp", ".mts", ".m2ts", ".ts", ".mpg", ".mpeg",
}
ALLOWED_MIME_PREFIXES = ("image/jpeg", "image/jpg", "image/png", "application/zip", "application/x-zip-compressed")

_FOLDER_RE = re.compile(r"/drive(?:/u/\d+)?/folders/([A-Za-z0-9_-]{10,})")
_FILE_RE = re.compile(r"/file/d/([A-Za-z0-9_-]{10,})")
_ID_PARAM_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")


class DriveImportError(ValueError):
    """Raised when a Google Drive link is invalid, private, or returns unsupported content."""


class _SkipNonImage(Exception):
    """Internal signal to skip a non-image (e.g. video) without aborting a folder import."""


@dataclass
class DriveFetchResult:
    items: list[tuple[str, bytes]]
    skipped_non_images: int = 0


def parse_drive_url(url: str) -> tuple[Literal["folder", "file"], str]:
    """Parse a Google Drive folder or file URL into ('folder'|'file', id)."""
    parsed = urlparse(url.strip())
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in ALLOWED_DRIVE_HOSTS:
        raise DriveImportError("Only https://drive.google.com/... links are supported")

    m_folder = _FOLDER_RE.search(parsed.path)
    if m_folder:
        return "folder", m_folder.group(1)

    m_file = _FILE_RE.search(parsed.path)
    if m_file:
        return "file", m_file.group(1)

    qs = parse_qs(parsed.query)
    raw_id = (qs.get("id") or [""])[0]
    if _ID_PARAM_RE.match(raw_id):
        if "folder" in parsed.path:
            return "folder", raw_id
        return "file", raw_id

    raise DriveImportError("Could not extract a Google Drive folder or file ID from the URL")


def _validate_response_origin(resp: httpx.Response) -> None:
    host = (resp.url.host or "").lower()
    if host == "accounts.google.com":
        raise DriveImportError("Google Drive link requires login. Share it as 'Anyone with the link'.")
    if not any(host == s.lstrip(".") or host.endswith(s) for s in ALLOWED_REDIRECT_SUFFIXES):
        raise DriveImportError(f"Blocked unexpected redirect host: {host}")


class _EmbeddedFolderParser(HTMLParser):
    """Extract file and subfolder entries from Google Drive embeddedfolderview HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.files: list[tuple[str, str]] = []
        self.folders: list[tuple[str, str]] = []
        self._cur_kind: Literal["file", "folder"] | None = None
        self._cur_id: str | None = None
        self._in_title = False
        self._title_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "a":
            href = attr_map.get("href") or ""
            m_file = _FILE_RE.search(href)
            if m_file:
                self._cur_kind = "file"
                self._cur_id = m_file.group(1)
                return
            m_folder = _FOLDER_RE.search(href)
            if m_folder:
                self._cur_kind = "folder"
                self._cur_id = m_folder.group(1)
        elif tag == "div" and "flip-entry-title" in (attr_map.get("class") or ""):
            self._in_title = True
            self._title_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "div" and self._in_title:
            self._in_title = False
            title = "".join(self._title_buf).strip()
            if self._cur_id and title:
                if self._cur_kind == "folder":
                    self.folders.append((self._cur_id, title))
                elif self._cur_kind == "file":
                    self.files.append((self._cur_id, title))
            self._cur_id = None
            self._cur_kind = None


def _filename_from_response(resp: httpx.Response, fallback_id: str) -> str:
    cd = resp.headers.get("content-disposition", "")
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, flags=re.IGNORECASE)
    if m:
        return PurePosixPath(m.group(1).strip()).name
    ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    ext_map = {"image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png", "application/zip": ".zip"}
    return f"{fallback_id}{ext_map.get(ct, '.jpg')}"


def _ensure_supported_ext(name: str, ct: str, data: bytes) -> str:
    if PurePosixPath(name).suffix.lower() in IMAGE_EXTS:
        return name
    if ct in ("image/jpeg", "image/jpg") or data.startswith(b"\xff\xd8\xff"):
        return f"{name}.jpg"
    if ct == "image/png" or data.startswith(b"\x89PNG\r\n\x1a\n"):
        return f"{name}.png"
    if ct in ("application/zip", "application/x-zip-compressed") or data.startswith(b"PK\x03\x04"):
        return f"{name}.zip"
    raise _SkipNonImage(f"Unsupported file type: {name} ({ct or 'unknown'})")


def _stream_download(
    client: httpx.Client,
    url: str,
    max_bytes: int,
    suggested_name: str | None,
    file_id: str,
) -> tuple[str, bytes, str]:
    with client.stream("GET", url) as resp:
        _validate_response_origin(resp)
        if resp.status_code in (401, 403):
            raise DriveImportError("Google Drive file is private. Set sharing to 'Anyone with the link'.")
        resp.raise_for_status()

        ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if ct.startswith("video/") or ct.startswith("audio/"):
            raise _SkipNonImage(f"Skipped media file ({ct})")

        cl = resp.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            raise DriveImportError(f"Drive file {suggested_name or file_id} exceeds size limit")

        data = resp.read()
        if len(data) > max_bytes:
            raise DriveImportError(f"Drive file {suggested_name or file_id} exceeds size limit")
        name = suggested_name or _filename_from_response(resp, file_id)
        return name, data, ct


def _download_drive_file(
    client: httpx.Client,
    file_id: str,
    suggested_name: str | None,
    max_bytes: int,
    api_key: str = "",
) -> tuple[str, bytes]:
    if api_key:
        url = f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&key={api_key}"
    else:
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"

    name, data, ct = _stream_download(client, url, max_bytes, suggested_name, file_id)
    if ct == "text/html":
        html = data.decode("utf-8", errors="ignore")
        m_confirm = re.search(r"confirm=([0-9A-Za-z_-]+)", html)
        token = m_confirm.group(1) if m_confirm else "t"
        fallback_url = f"https://drive.google.com/uc?export=download&confirm={token}&id={file_id}"
        name, data, ct = _stream_download(client, fallback_url, max_bytes, suggested_name, file_id)
        if ct == "text/html":
            raise DriveImportError(f"Could not download Drive file {file_id}; ensure it is publicly shared.")

    name = _ensure_supported_ext(name, ct, data)
    return name, data


def _is_candidate_entry(name: str, mime_type: str = "") -> bool:
    ext = PurePosixPath(name).suffix.lower()
    if ext in VIDEO_EXTS or mime_type.startswith("video/") or mime_type.startswith("audio/"):
        return False
    if ext in IMAGE_EXTS:
        return True
    if mime_type in ALLOWED_MIME_PREFIXES:
        return True
    return False


def _list_folder_entries(
    client: httpx.Client,
    root_folder_id: str,
    api_key: str,
    max_files: int,
    max_folders: int = 50,
) -> tuple[list[tuple[str, str]], int]:
    """Recursively collect and sort image/ZIP entries inside a Drive folder, skipping videos."""
    entries: list[tuple[str, str]] = []
    skipped_non_images = 0
    seen_files: set[str] = set()
    visited_folders: set[str] = {root_folder_id}
    queue: deque[tuple[str, str]] = deque([(root_folder_id, "")])

    while queue and len(entries) < max_files and len(visited_folders) <= max_folders:
        folder_id, prefix = queue.popleft()
        if api_key:
            page_token: str | None = None
            while len(entries) < max_files:
                params = {
                    "q": f"'{folder_id}' in parents and trashed = false",
                    "fields": "nextPageToken,files(id,name,mimeType)",
                    "pageSize": min(100, max_files - len(entries)),
                    "key": api_key,
                }
                if page_token:
                    params["pageToken"] = page_token
                resp = client.get("https://www.googleapis.com/drive/v3/files", params=params)
                _validate_response_origin(resp)
                if resp.status_code in (401, 403, 404):
                    raise DriveImportError("Google Drive folder is inaccessible or private.")
                resp.raise_for_status()
                body = resp.json()
                for item in body.get("files", []):
                    fid = item["id"]
                    name = item.get("name", "")
                    mime = (item.get("mimeType") or "").lower()
                    rel = f"{prefix}/{name}" if prefix else name
                    if mime == "application/vnd.google-apps.folder":
                        if fid not in visited_folders and len(visited_folders) < max_folders:
                            visited_folders.add(fid)
                            queue.append((fid, rel))
                        continue
                    if fid in seen_files:
                        continue
                    seen_files.add(fid)
                    if _is_candidate_entry(name, mime):
                        entries.append((fid, rel))
                        if len(entries) >= max_files:
                            break
                    else:
                        skipped_non_images += 1
                page_token = body.get("nextPageToken")
                if not page_token:
                    break
        else:
            resp = client.get(f"https://drive.google.com/embeddedfolderview?id={folder_id}#list")
            _validate_response_origin(resp)
            if resp.status_code in (401, 403, 404):
                raise DriveImportError("Google Drive folder is inaccessible. Share it as 'Anyone with the link'.")
            resp.raise_for_status()
            parser = _EmbeddedFolderParser()
            parser.feed(resp.text)

            for sub_id, sub_name in parser.folders:
                if sub_id not in visited_folders and len(visited_folders) < max_folders:
                    visited_folders.add(sub_id)
                    sub_prefix = f"{prefix}/{sub_name}" if prefix else sub_name
                    queue.append((sub_id, sub_prefix))

            for fid, name in parser.files:
                if fid in seen_files:
                    continue
                seen_files.add(fid)
                rel = f"{prefix}/{name}" if prefix else name
                if _is_candidate_entry(name):
                    entries.append((fid, rel))
                    if len(entries) >= max_files:
                        break
                else:
                    skipped_non_images += 1

    entries.sort(key=lambda item: (item[1].lower(), item[0]))
    return entries, skipped_non_images


@dataclass
class DriveFetchPlan:
    kind: Literal["folder", "file"]
    target_id: str
    entries: list[tuple[str, str]]
    skipped_non_images: int = 0


def plan_drive_fetch(
    url: str,
    api_key: str = "",
    max_files: int = 200,
    client: httpx.Client | None = None,
) -> DriveFetchPlan:
    """Resolve a Drive folder/file URL into sorted candidate entries without downloading file bytes."""
    kind, target_id = parse_drive_url(url)
    if kind == "file":
        return DriveFetchPlan(kind="file", target_id=target_id, entries=[(target_id, "")], skipped_non_images=0)

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        entries, skipped_non_images = _list_folder_entries(http, target_id, api_key=api_key, max_files=max_files)
        if not entries:
            extra = f" (ignored {skipped_non_images} video/non-image file(s))" if skipped_non_images else ""
            raise DriveImportError(
                f"No .jpg, .jpeg, .png, or .zip files found in this Google Drive folder{extra}."
            )
        return DriveFetchPlan(kind="folder", target_id=target_id, entries=entries, skipped_non_images=skipped_non_images)
    finally:
        if owns_client:
            http.close()


def iter_drive_plan(
    plan: DriveFetchPlan,
    api_key: str = "",
    max_file_bytes: int = 20 * 1024 * 1024,
    client: httpx.Client | None = None,
) -> Iterator[tuple[str, bytes]]:
    """Yield one (filename, bytes) item at a time so large folders never buffer all images in RAM."""
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        if plan.kind == "file":
            try:
                name, data = _download_drive_file(http, plan.target_id, None, max_file_bytes * 10, api_key=api_key)
            except _SkipNonImage as exc:
                raise DriveImportError(f"Drive link is not an image or ZIP archive ({exc}).") from exc
            yield (name, data)
            return

        for fid, rel in plan.entries:
            limit = max_file_bytes * 10 if rel.lower().endswith(".zip") else max_file_bytes
            try:
                dl_name, data = _download_drive_file(http, fid, rel, limit, api_key=api_key)
                yield (dl_name, data)
            except _SkipNonImage:
                plan.skipped_non_images += 1
    finally:
        if owns_client:
            http.close()


def fetch_drive_bundle(
    url: str,
    api_key: str = "",
    max_file_bytes: int = 20 * 1024 * 1024,
    max_files: int = 200,
    client: httpx.Client | None = None,
) -> DriveFetchResult:
    """Fetch sorted images (or ZIP archives) from a public Google Drive folder/file URL, skipping videos."""
    plan = plan_drive_fetch(url, api_key=api_key, max_files=max_files, client=client)
    items = list(iter_drive_plan(plan, api_key=api_key, max_file_bytes=max_file_bytes, client=client))
    items.sort(key=lambda item: item[0].lower())
    return DriveFetchResult(items=items, skipped_non_images=plan.skipped_non_images)


def fetch_drive_items(
    url: str,
    api_key: str = "",
    max_file_bytes: int = 20 * 1024 * 1024,
    max_files: int = 200,
    client: httpx.Client | None = None,
) -> list[tuple[str, bytes]]:
    """Convenience wrapper returning only the sorted (path, bytes) pairs."""
    return fetch_drive_bundle(url, api_key=api_key, max_file_bytes=max_file_bytes, max_files=max_files, client=client).items
