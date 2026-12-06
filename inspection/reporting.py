"""Portable inspection bundles and review history and recorded model provenance."""
import json
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED


def write_bundle(db, key, output):
    record = db.get(key)
    files = (record["media"], "observations.csv")
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("inspection.json", json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False))
        for name in files:
            bundle.write(db.artifact(key, name), arcname=name,
                         compress_type=ZIP_STORED if name == "annotated.mp4" else ZIP_DEFLATED)
