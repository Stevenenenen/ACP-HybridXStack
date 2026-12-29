"""Install only the model assets required by the frozen Windows predictor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cache_dir():
    # Match predictor.features.extract.snapshots without importing the offline engine.
    local = ROOT / "local.json"
    settings = read_json(local) if local.exists() else {}
    home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")))
    return Path(os.getenv("ACP_HF_CACHE") or settings.get("hf_cache")
                or os.getenv("HF_HUB_CACHE") or home / "hub").absolute()


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, size, digest):
    if path.stat().st_size != size or sha256(path) != digest:
        raise ValueError(
            f"Model file size or SHA-256 mismatch: {path}\n"
            "No existing file was replaced. Move this file aside or select "
            "a fresh ACP_HF_CACHE, then run Install.bat again."
        )


def fetch(cache, source, name):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=source["repo"], revision=source["revision"],
                    filename=name, cache_dir=str(cache), token=False, etag_timeout=30)


def prepare(cache, encoders, manifest, check_only=False):
    if manifest.keys() != encoders.keys():
        raise ValueError("Encoder manifest does not match checkpoints/model.json.")
    print(f"Model cache: {cache}")
    pending = []
    reused = 0
    for key, source in encoders.items():
        base = cache / ("models--" + source["repo"].replace("/", "--"))
        folder = base / "snapshots" / source["revision"]
        print(f"{source['repo']} @ {source['revision']}")
        for name, (size, digest) in manifest[key].items():
            path = folder / name
            if path.is_file():
                print(f"  Checking {name} ({size:,} bytes)")
                verify(path, size, digest)
                reused += 1
            else:
                print(f"  Missing: {name}")
                pending.append((source, path, size, digest))

    if pending:
        total = sum(item[2] for item in pending)
        print(f"{len(pending)} missing file(s), {total:,} bytes before cache reuse.")
        if check_only or os.getenv("HF_HUB_OFFLINE", "").upper() in ("1", "ON", "YES", "TRUE"):
            raise RuntimeError("Offline check: missing model files. Run Install.bat online.")
        for i, (source, path, size, digest) in enumerate(pending, 1):
            print(f"  [{i}/{len(pending)}] Fetching {source['repo']}/{path.name}")
            fetch(cache, source, path.name)
            verify(path, size, digest)
    print(f"Verified encoder files: {reused} already present, {len(pending)} restored.")


def smoke_test(encoders):
    # Keep the online downloader and the offline inference imports separate.
    sys.path.insert(0, str(ROOT))
    import app
    import desktop
    from predictor import engine
    from predictor.features.esm import EsmForDPLM
    from transformers import T5EncoderModel, T5Tokenizer

    paths = engine.extract.snapshots(ROOT, encoders)
    index = read_json(paths["dplm2"] / "pytorch_model.bin.index.json")
    shards = set(index["weight_map"].values())
    if shards != {n for n in read_json(ROOT / "scripts/encoder_files.json")["dplm2"]
                  if n.endswith(".bin")}:
        raise ValueError("Unexpected DPLM-2 shard index.")
    if not (ROOT / "frontend/index.html").is_file():
        raise FileNotFoundError("Missing frontend/index.html. Extract the complete project.")
    print("Offline predictor imports and local model paths OK.")
    if sys.platform == "win32" and not has_webview2():
        print("WARNING: WebView2 Runtime was not detected. See README.md for browser mode.")


def has_webview2():
    import winreg
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                access = winreg.KEY_READ | view
                with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\EdgeUpdate\Clients", 0, access) as clients:
                    for i in range(winreg.QueryInfoKey(clients)[0]):
                        with winreg.OpenKey(clients, winreg.EnumKey(clients, i)) as client:
                            if ("WebView2" in winreg.QueryValueEx(client, "name")[0]
                                    and winreg.QueryValueEx(client, "pv")[0] not in ("", "0.0.0.0")):
                                return True
            except OSError:
                continue
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Never download missing files")
    mode.add_argument("--smoke-test", action="store_true", help="Check offline runtime imports")
    args = parser.parse_args()
    config = read_json(CHECKPOINTS / "model.json")
    if args.smoke_test:
        smoke_test(config["encoders"])
        return
    for name, digest in config["sha256"].items():
        path = CHECKPOINTS / name
        if not path.is_file() or sha256(path) != digest:
            raise RuntimeError(f"Missing or damaged checkpoint: {name}. Extract the full project again.")
    print(f"Verified {len(config['sha256'])} bundled checkpoint files.")
    prepare(cache_dir(), config["encoders"], read_json(ROOT / "scripts/encoder_files.json"),
            check_only=args.check_only)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        sys.exit(f"Setup error ({type(error).__name__}): {error}")
