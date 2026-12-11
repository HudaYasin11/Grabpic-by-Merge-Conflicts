"""Google Drive public folder/file importer with strict host SSRF guards."""
import re
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import parse_qs, urlparse

import httpx

ALLOWED_DRIVE_HOSTS = {"drive.google.com", "docs.google.com", "drive.usercontent.google.com"}
ALLOWED_REDIRECT_SUFFIXES = (".google.com", ".googleusercontent.com")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".zip"}

_FOLDER_RE = re.compile(r"/drive(?:/u/\d+)?/folders/([A-Za-z0-9_-]{10,})")
_FILE_RE = re.compile(r"/file/d/([A-Za-z0-9_-]{10,})")
_ID_PARAM_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")


class DriveImportError(ValueError):
    """Raised when a Google Drive link is invalid, private, or returns unsupported content."""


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
    """Extract (file_id, filename) pairs from Google Drive embeddedfolderview HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: list[tuple[str, str]] = []
        self._cur_id: str | None = None
        self._in_title = False
        self._title_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "a":
            href = attr_map.get("href") or ""
            m = _FILE_RE.search(href)
            if m:
                self._cur_id = m.group(1)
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
                self.entries.append((self._cur_id, title))
            self._cur_id = None


def _filename_from_response(resp: httpx.Response, fallback_id: str) -> str:
    cd = resp.headers.get("content-disposition", "")
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', cd, flags=re.IGNORECASE)
    if m:
        return PurePosixPath(m.group(1).strip()).name
    ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    ext_map = {"image/jpeg": ".jpg", "image/png": ".png", "application/zip": ".zip"}
    return f"{fallback_id}{ext_map.get(ct, '.jpg')}"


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

    resp = client.get(url)
    _validate_response_origin(resp)
    if resp.status_code in (401, 403):
        raise DriveImportError("Google Drive file is private. Set sharing to 'Anyone with the link'.")
    resp.raise_for_status()

    ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    if ct == "text/html":
        # Fallback once to uc?export=download if usercontent returned confirmation HTML
        m_confirm = re.search(r'confirm=([0-9A-Za-z_-]+)', resp.text)
        token = m_confirm.group(1) if m_confirm else "t"
        resp = client.get(f"https://drive.google.com/uc?export=download&confirm={token}&id={file_id}")
        _validate_response_origin(resp)
        resp.raise_for_status()
        ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if ct == "text/html":
            raise DriveImportError(f"Could not download Drive file {file_id}; ensure it is publicly shared.")

    data = resp.content
    if len(data) > max_bytes:
        raise DriveImportError(f"Drive file {suggested_name or file_id} exceeds size limit")
    name = suggested_name or _filename_from_response(resp, file_id)
    return name, data


def _list_folder_entries(
    client: httpx.Client,
    folder_id: str,
    api_key: str,
    max_files: int,
) -> list[tuple[str, str]]:
    if api_key:
        entries: list[tuple[str, str]] = []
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
                name = item.get("name", "")
                if PurePosixPath(name).suffix.lower() in IMAGE_EXTS:
                    entries.append((item["id"], name))
            page_token = body.get("nextPageToken")
            if not page_token:
                break
        return entries

    resp = client.get(f"https://drive.google.com/embeddedfolderview?id={folder_id}#list")
    _validate_response_origin(resp)
    if resp.status_code in (401, 403, 404):
        raise DriveImportError("Google Drive folder is inaccessible. Share it as 'Anyone with the link'.")
    resp.raise_for_status()
    parser = _EmbeddedFolderParser()
    parser.feed(resp.text)
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for fid, name in parser.entries:
        if fid in seen:
            continue
        seen.add(fid)
        if PurePosixPath(name).suffix.lower() in IMAGE_EXTS:
            out.append((fid, name))
        if len(out) >= max_files:
            break
    return out


def fetch_drive_items(
    url: str,
    api_key: str = "",
    max_file_bytes: int = 10 * 1024 * 1024,
    max_files: int = 200,
    client: httpx.Client | None = None,
) -> list[tuple[str, bytes]]:
    """Fetch supported images (or ZIP archives) from a public Google Drive folder or file URL."""
    kind, target_id = parse_drive_url(url)
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        if kind == "file":
            # Allow a single shared ZIP archive up to 10x single-image limit (bounded)
            name, data = _download_drive_file(http, target_id, None, max_file_bytes * 10, api_key=api_key)
            return [(name, data)]

        entries = _list_folder_entries(http, target_id, api_key=api_key, max_files=max_files)
        if not entries:
            raise DriveImportError(
                "No .jpg, .jpeg, .png, or .zip files found in this Google Drive folder "
                "(or the folder is private)."
            )
        items: list[tuple[str, bytes]] = []
        for fid, name in entries:
            limit = max_file_bytes * 10 if name.lower().endswith(".zip") else max_file_bytes
            dl_name, data = _download_drive_file(http, fid, name, limit, api_key=api_key)
            items.append((dl_name, data))
        return items
    finally:
        if owns_client:
            http.close()
