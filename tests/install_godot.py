"""Install the pinned Godot test executable and verify its official release checksum."""

import hashlib
import os
import platform
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from interactionbench.scenes import https_open

RELEASE = "4.4.1-stable"
# Official SHA512-SUMS.txt in the release, not a digest supplied by the download itself.
ASSETS = {
    "Linux": (
        "Godot_v4.4.1-stable_linux.x86_64.zip",
        "ef4e76880a514257175544952c61191106fdef3095b909bafed9fcbeb230c3e5533920a0f3012882dd4bbde83028a67549825794e2d2c3cf76eba7918b71370e",
        "Godot_v4.4.1-stable_linux.x86_64",
    ),
    "Darwin": (
        "Godot_v4.4.1-stable_macos.universal.zip",
        "e72933ed15db495a29c918b27adc83596b6a4dc59ec72c927e1591333df14f0eb57c515a94f9f5a0ed8a13053d55f6aedf56f2a2d828add2ef3f79c698db714b",
        "Godot.app/Contents/MacOS/Godot",
    ),
    "Windows": (
        "Godot_v4.4.1-stable_win64.exe.zip",
        "266978b803f7532edc69bdd5d8c4fdced0ea97aef1224a8879616398a2559e135520e186add06b532aa92bdfeecf6ac024634024de4b3abd69f6c34e6d6d0563",
        "Godot_v4.4.1-stable_win64_console.exe",
    ),
}


def main() -> None:
    archive, expected, executable = ASSETS[platform.system()]
    if platform.system() == "Linux" and platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("This CI installer selects the Linux x86_64 test binary")
    destination = (
        Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir())) / "interactionbench-godot"
    )
    destination.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        f"https://github.com/godotengine/godot/releases/download/{RELEASE}/{archive}"
    )
    zipped = destination / archive
    with https_open(request, timeout=180) as response, zipped.open("wb") as output:
        while block := response.read(1 << 20):
            output.write(block)
    with zipped.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha512").hexdigest()
    if actual != expected:
        raise RuntimeError("Godot does not match the official pinned SHA-512; refusing extraction")
    with zipfile.ZipFile(zipped) as source:
        for name in source.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise RuntimeError(f"Godot archive member escapes its directory: {name}")
        source.extractall(destination)
    binary = destination / executable
    binary.chmod(0o755)
    if environment := os.environ.get("GITHUB_ENV"):
        with Path(environment).open("a", encoding="utf-8") as output:
            output.write(f"GODOT={binary}\n")
    print(binary)


if __name__ == "__main__":
    main()
