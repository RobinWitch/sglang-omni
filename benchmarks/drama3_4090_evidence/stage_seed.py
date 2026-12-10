"""Materialize the official English split without changing row order or prompts."""

from pathlib import Path
import hashlib
import pyarrow.parquet as pq

source = Path("assets/seed/en-00000-of-00001.parquet")
with source.open("rb") as stream:
    assert (
        hashlib.file_digest(stream, "sha256").hexdigest()
        == "5849b41b49cae996328c06d2c5791717c3bafc369bddfa1ec4f86761bb8bc0ca"
    )
directory = source.parent
references = directory / "refs"
references.mkdir(exist_ok=True)
rows = pq.read_table(source).to_pylist()
assert len(rows) == len({row["sample_id"] for row in rows}) == 1088
lines = []
for index, row in enumerate(rows):
    target = references / f"{index:04d}.wav"
    target.write_bytes(row["ref_audio"]["bytes"])
    values = [
        row["sample_id"],
        row["ref_text"],
        str(target.relative_to(directory)),
        row["target_text"],
    ]
    assert all(
        "|" not in field and "\n" not in field and "\r" not in field for field in values
    )
    lines.append("|".join(values) + "\n")
(directory / "meta.lst").write_text("".join(lines), encoding="utf-8")
print(f"Staged {len(lines)} English references.")
