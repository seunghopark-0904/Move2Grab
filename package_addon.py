# SPDX-License-Identifier: GPL-3.0-or-later
"""Package the legacy add-on without the repository or local preferences."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import hashlib
root = Path(__file__).resolve().parent
source = root / "move2grab" / "__init__.py"
compile(source.read_bytes(), str(source), "exec")
archive = root / "Move2Grab-3.6.0.zip"
with ZipFile(archive, "w") as z:
    for path in (source, root / "LICENSE"):
        item = ZipInfo("move2grab/" + path.name, (2026, 12, 25, 0, 0, 0))
        item.create_system = 3
        item.external_attr = 0o100644 << 16
        z.writestr(item, path.read_bytes(), compress_type=ZIP_DEFLATED)
print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)
