"""Загрузка и проверка контрольной суммы оригинального архива UCI."""
from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from ssl import create_default_context
from urllib.request import urlopen
from zipfile import ZipFile

import certifi

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "hydraulics.zip"
URL = "https://zenodo.org/records/1323611/files/data.zip?download=1"
SHA256 = {
    "EPS1.txt": "2a8d13ca793bb36c0ec4afd27b0103b97b3c1b5a176677be5e7a2ae98c277ab9",
    "FS1.txt": "7ff09b17047f776befc136b7902bc7bd4419f96dc107a7ae94d8c412effe0375",
    "PS1.txt": "168e2e663bb511043a15a9c978b93a6e0280b27b113133d0a26f738170af39c0",
    "profile.txt": "867987ca884b2f0fd607ad3918329eba887d095af2befa21122cea518eaa584a",
}


def verify(path):
    with ZipFile(path) as archive:
        members = {p.rsplit("/", 1)[-1]: p for p in archive.namelist()}
        for name, signature in SHA256.items():
            if name not in members:
                raise ValueError(f"В архиве отсутствует {name}")
            with archive.open(members[name]) as stream:
                if file_digest(stream, "sha256").hexdigest() != signature:
                    raise ValueError(f"SHA-256 не совпадает для {name}")
    return path


def download(force=False):
    if ARCHIVE.exists() and not force:
        return verify(ARCHIVE)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    partial = ARCHIVE.with_suffix(".tmp")
    try:
        context = create_default_context(cafile=certifi.where())
        with urlopen(URL, context=context, timeout=100) as response, partial.open("wb") as target:
            copyfileobj(response, target)
        verify(partial)
        partial.replace(ARCHIVE)
    finally:
        partial.unlink(missing_ok=True)
    return ARCHIVE


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    try:
        download(parser.parse_args().force)
        print("Проверены SHA-256 четырёх исходных файлов.")
    except (OSError, ValueError) as error:
        parser.exit(2, f"Ошибка: {error}\n")
