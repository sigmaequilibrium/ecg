"""Download single PTB-XL records and their PTB-XL+ boundaries from PhysioNet."""

from __future__ import annotations

import http.client
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import EcgError
from .analysis import choose_records
from .sources import LEADS, PtbXl

PTB_XL = "https://physionet.org/files/ptb-xl/1.0.3/"
PTB_XL_PLUS = "https://physionet.org/files/ptb-xl-plus/1.0.1/"

TRIES = 4
WAIT_S = 2.0  # before the second try, then twice as long each time

# Ten records of each split, each from another patient. docs/validation.md says how they were drawn.
DEFAULT_RECORDS = (
    "2782 4152 5140 5801 8954 10821 15927 18772 19683 20584 "  # training
    "30 849 3416 8393 10045 11915 14921 16772 17402 19136 "  # validation
    "245 707 799 943 968 7811 7919 14565 16288 21363"  # test
).split()


def fetch(folder, records=None, say=print) -> list[str]:
    """Download the records one file after the other. Return the ids of those that failed.

    Files that are already there are not downloaded again.
    """
    signals, boundaries = Path(folder) / "ptb-xl", Path(folder) / "ptb-xl-plus"
    if download(PTB_XL + "ptbxl_database.csv", signals / "ptbxl_database.csv"):
        say("Downloaded the list of records.")
    chosen, _ = choose_records(PtbXl(signals).records, records or DEFAULT_RECORDS)
    failed = []
    for number, info in enumerate(chosen, start=1):
        files = [(PTB_XL, signals, name) for name in _signal_files(int(info.record_id))]
        files += [(PTB_XL_PLUS, boundaries, name) for name in _boundary_files(int(info.record_id))]
        try:
            new = sum(download(base + name, root / name) for base, root, name in files)
        except EcgError as error:
            say(f"{number} of {len(chosen)}: record {info.record_id} failed. {error}")
            failed.append(info.record_id)
        else:
            state = f"{new} files" if new else "already there"
            say(f"{number} of {len(chosen)}: record {info.record_id}, {state}")
    return failed


# Both data sets name their files after the record number. The names are built here
# and not taken from the downloaded table, so no file can land in another folder.


def _signal_files(number: int) -> list[str]:
    stem = f"records500/{number // 1000 * 1000:05d}/{number:05d}_hr"
    return [f"{stem}.hea", f"{stem}.dat"]


def _boundary_files(number: int) -> list[str]:
    stem = f"fiducial_points/ecgdeli/{number // 1000 * 1000:05d}/{number:05d}_points"
    return [f"{stem}_{name}.atr" for name in (*(f"lead_{lead}" for lead in LEADS), "global")]


def download(url: str, path: Path) -> bool:
    """Download one file and check its size. Return False if it was already there.

    The file grows under the name <name>.part and gets its real name when it is
    complete. After a break the download goes on where it stopped.
    """
    if path.is_file():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    problem = ""
    for attempt in range(TRIES):
        if attempt:
            time.sleep(WAIT_S * 2 ** (attempt - 1))
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                if reply.status != 206:  # the server sends the file from its start
                    have = 0
                length = reply.headers.get("Content-Length")
                if length is None:
                    raise EcgError(f"The server does not say how long {url} is, so nothing can check it.")
                with open(part, "ab" if have else "wb") as handle:
                    shutil.copyfileobj(reply, handle)
        except urllib.error.HTTPError as error:
            error.close()
            if error.code == 416:  # the part does not fit the file, so start again
                part.unlink(missing_ok=True)
            elif error.code < 500 and error.code != 429:
                raise EcgError(f"The server answered {error.code} for {url}.") from None
            problem = f"the server answered {error.code}"
        except (OSError, http.client.HTTPException) as error:
            problem = str(error) or type(error).__name__
        else:
            size = part.stat().st_size
            if size == have + int(length):
                os.replace(part, path)
                return True
            problem = f"got {size} bytes instead of {have + int(length)}"
    raise EcgError(f"Could not download {url}: {problem}. Run the command again to go on.")
