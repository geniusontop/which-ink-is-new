"""Read the original Pendigits training partition for a writer transfer test.

The UCI archive (Alpaydin and Alimoglu, doi:10.24432/C5MG6K) documents
30 training and 14 separate test writers in pendigits-orig.names. Writer
and record numbers are local to each file. Keep the partition in all keys
when matching results. As in audit.pendigits, coordinates stay in original
tablet units until examples.example renders each observation.
"""
from collections import Counter
import hashlib
import re
import subprocess
from zipfile import ZipFile

import numpy as np

from examples import DATA, length


TRAIN_COUNTS = {w: 250 for w in range(1, 31)}
TRAIN_COUNTS.update({1: 249, 17: 247, 27: 249, 30: 249})
# Sum the tra, cv and wdep rows in pendigits-orig.names.
TRAIN_DIGITS = (780, 779, 780, 719, 780, 720, 720, 778, 719, 719)


def _trace(strokes):
    # Preserve the order of points and pen lifts. Ignore labels and IDs.
    return tuple(p.tobytes() for p in strokes)


def writers():
    """Yield all 7,494 (writer, record, strokes) tuples in archive order."""
    from audit.pendigits import DIGEST, digits

    archive = DATA / "digits.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Pendigits archive differs from the pinned UCI release")
    with ZipFile(archive) as source:
        packed = source.read("pendigits-orig.tra.Z")
    raw = subprocess.run(["gzip", "-dc"], input=packed, stdout=subprocess.PIPE,
                         check=True).stdout.decode("ascii")

    seen = {}
    for w, j, _, strokes in digits():
        seen[_trace(strokes)] = ("test", w, j)
    if len(seen) != 3498:
        raise ValueError("Expected 3,498 distinct test traces")

    expected = {(w, j) for w, n in TRAIN_COUNTS.items() for j in range(1, n + 1)}
    labels = Counter()
    records = []
    for block in raw.split(".SEGMENT DIGIT")[1:]:
        head, comment, body = block.split("\n", 2)
        tag, label, writer, record = comment.split()
        w, j = int(writer), int(record)
        if (tag != ".COMMENT" or not re.fullmatch(r"[0-9]", label)
                or not head.strip().endswith(f'"{label}"') or (w, j) not in expected):
            raise ValueError(f"Invalid or repeated training record: {comment}")
        expected.remove((w, j))
        labels[int(label)] += 1
        strokes = [np.fromstring(chunk, sep=" ").reshape(-1, 2)
                   for chunk in re.findall(r"\.PEN_DOWN\s+(.*?)\.PEN_UP", body, re.S)]
        if (not strokes or len(strokes) != body.count(".PEN_DOWN")
                or len(strokes) != body.count(".PEN_UP")
                or any(not len(p) or not np.isfinite(p).all() for p in strokes)
                or max(map(length, strokes)) <= 0):
            raise ValueError(f"Invalid training trace at {(w, j)}")
        trace = _trace(strokes)
        if trace in seen:
            raise ValueError(f"Training trace {(w, j)} duplicates {seen[trace]}")
        seen[trace] = ("train", w, j)
        records.append((w, j, strokes))
    if (expected or len(records) != 7494
            or tuple(labels[i] for i in range(10)) != TRAIN_DIGITS):
        raise ValueError("Unexpected Pendigits training IDs or class counts")
    yield from records
