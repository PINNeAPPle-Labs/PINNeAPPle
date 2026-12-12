"""Extract only the two files required by a serialized surrogate."""
from pathlib import Path, PurePosixPath
from io import BytesIO
import stat
import zipfile


def extract_surrogate(raw: bytes, destination: Path, *, max_bytes: int = 256 * 1024**2) -> Path:
    if len(raw) > max_bytes:
        raise ValueError("archive exceeds size limit")
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > 64 or sum(e.file_size for e in entries) > max_bytes:
            raise ValueError("archive exceeds extraction limits")
        files = {}
        seen = set()
        for entry in entries:
            name = entry.filename
            path = PurePosixPath(name)
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (not name or path.is_absolute() or ".." in path.parts
                    or "\\" in name or ":" in name or mode not in (0, stat.S_IFREG, stat.S_IFDIR)
                    or path in seen or entry.flag_bits & 1):
                raise ValueError("unsafe archive member")
            seen.add(path)
            if entry.is_dir():
                continue
            if path.name not in ("card.json", "model.pkl") or path.name in files:
                raise ValueError("unexpected or duplicate archive member")
            files[path.name] = (path, entry)
        if set(files) != {"card.json", "model.pkl"}:
            raise ValueError("archive must contain card.json and model.pkl")
        if files["card.json"][0].parent != files["model.pkl"][0].parent:
            raise ValueError("model and card must share a directory")
        destination.mkdir(parents=True, exist_ok=False)
        remaining = max_bytes
        for name, (_, entry) in files.items():
            with archive.open(entry) as source, (destination / name).open("xb") as target:
                while chunk := source.read(65536):
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("archive exceeds extraction limit")
                    target.write(chunk)
    return destination
