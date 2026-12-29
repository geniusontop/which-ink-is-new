"""Read only the authors' preprocessed complete text records, pinned by writer and bytes."""

import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from examples import DATA

REV = "477ca92bac3325eae420f54a8b3b1a2284a6484f"
URL = f"https://codeload.github.com/CognitiveModeling/DigiLeTs/zip/{REV}"
ARCHIVE = DATA / "digilets.zip"
DIGEST = "a8528ddedaa7bc74e1f30623677d660ee182b9026c78279c609edb5549e7c7a3"


def checked(path):
    h = hashlib.sha256()
    with ZipFile(path) as z:
        names = sorted(z.namelist())
        assert len(names) == len(set(names)) == 77
        for name in names:
            assert len(name) == 3 and name.isdecimal()
            h.update(name.encode() + hashlib.sha256(z.read(name)).digest())
    assert h.hexdigest() == DIGEST
    return [int(k) for k in names]


def prepare(source=None):
    DATA.mkdir(exist_ok=True)
    if ARCHIVE.exists():
        return checked(ARCHIVE)
    with TemporaryDirectory(dir=DATA) as folder:
        temp = Path(folder)
        if source is None:
            source = temp / "source.zip"
            with urlopen(URL, timeout=180) as f, source.open("wb") as out:
                shutil.copyfileobj(f, out)
        short = temp / "digilets.zip"
        with ZipFile(source) as src, ZipFile(short, "w", compression=ZIP_DEFLATED) as dst:
            for entry in sorted(src.namelist()):
                if "/data/preprocessed/complete/" in entry and not entry.endswith(("/", "_info")):
                    # Omit the age, gender, handedness and date included in source filenames.
                    dst.writestr(Path(entry).name[:3], src.read(entry))
        ids = checked(short)
        short.replace(ARCHIVE)
        return ids


def records():
    writers = prepare()
    with ZipFile(ARCHIVE) as z:
        for w in writers:
            raw = z.read(f"{w:03}").splitlines()
            assert len(raw) == 620
            for j, row in enumerate(raw[::2]):
                a = np.fromstring(row, sep=" ").reshape(-1, 5)
                # A nonzero down marker indicates the start of a new stroke.
                assert np.isfinite(a).all() and a[0, 3] == 1
                strokes = np.split(a[:, :3].copy(), np.flatnonzero(a[1:, 3]) + 1)
                assert any(np.ptp(x[:, :2], axis=0).max() > 0 for x in strokes)
                yield w, j, strokes
