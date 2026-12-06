"""Stage publishable outputs with the destination directory's access permissions."""
from contextlib import contextmanager
from pathlib import Path
import shutil
from uuid import uuid4


@contextmanager
def staging(parent):
    parent = Path(parent).resolve(strict=True)
    stage = parent / f".gallery-stage-{uuid4().hex}"
    stage.mkdir()
    try:
        yield stage
    finally:
        if stage.exists() and stage.resolve().parent == parent:
            shutil.rmtree(stage)
