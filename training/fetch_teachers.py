"""Download and verify an external teacher used only during training."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

TEACHERS = {
    "text": ("zh_sim_g2.pth", "https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/zh_sim_g2.zip",
             "cb678fdef09d651e7763ca551ad790dc89f0b2e3d2a640484330e338fb574c7a"),
    "face": ("sface.onnx", "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
             "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
             "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fetch(which, directory):
    name, url, expected = TEACHERS[which]
    directory.mkdir(exist_ok=True, parents=True)
    dest = directory / name
    if dest.exists():
        if digest(dest) != expected:
            raise ValueError(f"Existing teacher failed SHA-256 verification: {dest}")
        return dest
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        download = Path(temporary) / "download"
        with urlopen(url, timeout=90) as source, download.open("wb") as out:
            shutil.copyfileobj(source, out)
        if which == "text":
            data = Path(temporary) / name
            with ZipFile(download) as archive, archive.open(name) as source, data.open("wb") as out:
                shutil.copyfileobj(source, out)
        else:
            data = download
        if digest(data) != expected:
            raise ValueError(f"Downloaded teacher failed SHA-256 verification: {name}")
        os.replace(data, dest)
    return dest

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", choices=TEACHERS)
    ap.add_argument("directory", type=Path)
    args = ap.parse_args()
    print(fetch(args.which, args.directory))
