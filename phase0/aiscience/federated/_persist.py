"""Atomic JSON persistence for the federated ledger files.

`open(path, "w")` + `json.dump` truncates the only copy of the cumulative FDR family before the
new content is on disk: a serialisation error, a full disk or a kill mid-write leaves a corrupt
file, and the family (and, online, the LORD++ clock) can then only be restarted from zero.
`atomic_write_json` serialises first, writes a temporary file in the same directory, flushes and
fsyncs it, then renames it over the target with `os.replace` (atomic within one filesystem). On
any failure the temporary file is removed and the previous file is left as it was. stdlib only.
"""
from __future__ import annotations

import json
import os
import secrets


def _open_temp(directory: str, base: str) -> tuple[int, str]:
    """Create a new, unique temp file next to the target. Mode 0o666 is filtered by the umask, so a
    new ledger gets the same permissions `open(path, 'w')` gave it (mkstemp would force 0o600)."""
    for _ in range(100):
        tmp = os.path.join(directory, f"{base}.{secrets.token_hex(6)}.tmp")
        try:
            return os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666), tmp
        except FileExistsError:
            continue
    raise FileExistsError(f"could not create a temporary file for {base!r} in {directory!r}")


def atomic_write_json(path, data) -> None:
    """Write `data` as JSON to `path` so that `path` holds either the old or the new content, never
    a partial file. An existing file's permission bits are kept. The JSON text is the same as
    `json.dump(data, f)` produced."""
    text = json.dumps(data)                       # a serialisation error cannot touch the disk
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = _open_temp(directory, os.path.basename(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, os.stat(path).st_mode & 0o7777)
        except FileNotFoundError:
            pass                                  # a new file keeps the umask-filtered default
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    try:                                          # make the rename itself durable (POSIX)
        dfd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dfd)
    except OSError:
        pass
    finally:
        os.close(dfd)
