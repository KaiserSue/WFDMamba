from contextlib import contextmanager
import json
from pathlib import Path
import tempfile


@contextmanager
def atomic_file(path: Path, mode: str):
    with tempfile.NamedTemporaryFile(
        mode=mode, dir=path.parent, prefix=f".wfdmamba-{path.name}-", suffix=".tmp",
        delete=False, encoding=None if "b" in mode else "utf-8",
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    with atomic_file(path, "w") as stream:
        json.dump(data, stream, allow_nan=False)
        stream.write("\n")
