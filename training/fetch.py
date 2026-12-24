"""Optional Colab-only COCO export of a Roboflow dataset version.

The default is the clean fork of LaundryMate WashingSymbols (CC BY 4.0): version 1 of
ric-development/washingsymbols-7l6gp, made with Auto-Orient only and no augmentation.

Roboflow's "Export a dataset version" endpoint is documented at
https://docs.roboflow.com/reference/platform/rest-api/platform-api-openapi
"""

import json
import re
import time
from contextlib import closing, contextmanager
from http.client import HTTPSConnection
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit
from zipfile import ZipFile

DEFAULT = ("ric-development", "washingsymbols-7l6gp", 1)
_LIMIT = 2 * 1024**3  # Reject unexpectedly large downloads.


class FetchError(RuntimeError):
    """Messages deliberately omit API keys, signed links and server responses."""


def export_url(workspace: str, project: str, version: int) -> str:
    """Build the only URL that may receive the API key, from plain Roboflow slugs."""
    slug = re.compile(r"[a-z0-9][a-z0-9-]{0,99}")
    if not (slug.fullmatch(workspace) and slug.fullmatch(project)):
        raise FetchError("Use the lowercase workspace and project slugs from the Roboflow URL.")
    if isinstance(version, bool) or not isinstance(version, int) or not 0 < version < 100000:
        raise FetchError("Use a positive Roboflow version number.")
    return f"https://api.roboflow.com/{workspace}/{project}/{version}/coco"


@contextmanager
def _get(url, key=None, api=None):
    parts = urlsplit(url)
    host = parts.hostname or ""
    allowed = host.endswith((".roboflow.com", ".roboflow.ai", ".storage.googleapis.com")) or host in {
        "storage.googleapis.com",
        "firebasestorage.googleapis.com",
    }
    if not allowed or parts.scheme != "https" or parts.netloc.lower() != host:
        raise FetchError("Unexpected export host. Use a manual COCO ZIP upload.")
    headers = {"User-Agent": "carelabel-reader-training/1"}
    if key is not None:
        if api is None or url != api:
            raise FetchError("Refusing to forward API credentials.")
        headers["Authorization"] = f"Bearer {key}"
    target = parts.path + ("?" + parts.query if parts.query else "")
    # New connection per request. No automatic redirects, cookies or .netrc.
    with closing(HTTPSConnection(host, timeout=60)) as connection:
        connection.set_debuglevel(0)
        connection.request("GET", target, headers=headers)
        with connection.getresponse() as response:
            yield response


def _export_link(key, api):
    for _ in range(100):
        with _get(api, key, api) as response:
            if response.status == 200:
                info = json.loads(response.read(1024**2))
                if info.get("ready") is not False:
                    return info["export"]["link"]
            elif response.status != 202:
                raise FetchError(
                    f"Roboflow export failed (HTTP {response.status}). "
                    "Check version:export access and quota or upload a COCO ZIP."
                )
        time.sleep(3)
    raise FetchError("Roboflow is still preparing the export. Retry later.")


def _download(url, key, output):
    for _ in range(6):
        if key in unquote(url):
            raise FetchError("Refusing to forward API credentials.")
        with _get(url) as response:
            if response.status in (301, 302, 303, 307, 308):
                url = urljoin(url, response.getheader("Location"))
                continue
            if response.status != 200:
                raise FetchError(f"Dataset download failed (HTTP {response.status}).")
            while chunk := response.read(1024**2):
                if output.tell() + len(chunk) > _LIMIT:
                    raise FetchError("Dataset exceeds the 2 GiB download limit.")
                output.write(chunk)
            return
    raise FetchError("Too many dataset download redirects.")


def fetch(
    key: str, destination: Path, workspace=DEFAULT[0], project=DEFAULT[1], version=DEFAULT[2]
) -> Path:
    """Save a new ZIP without extracting or executing any downloaded content."""
    api = export_url(workspace, project, version)
    if not key or not key.strip() or any(c.isspace() for c in key):
        raise FetchError("Supply a valid Roboflow key using Colab Secrets.")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        success = False
        try:
            _download(_export_link(key, api), key, output)
            output.flush()
            with ZipFile(destination) as archive:
                if not any(Path(name).name == "_annotations.coco.json" for name in archive.namelist()):
                    raise FetchError("Export does not contain COCO annotations.")
            success = True
        except FetchError:
            raise
        except Exception:  # noqa: BLE001 - redact all third-party error details
            # Network libraries can include a complete signed URL in exceptions.
            raise FetchError("Could not fetch a valid COCO ZIP. Retry or upload one manually.") from None
        finally:
            if not success:
                output.close()
                destination.unlink(missing_ok=True)
    return destination
