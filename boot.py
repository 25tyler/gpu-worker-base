"""Worker start-up, baked into the public base image (cloud/Dockerfile). The image holds only open-source parts;
the Labprint code and the model weights are fetched from R2 here, once per worker, then the handler starts.

R2 keys (under BUNDLE_PREFIX, default cloud-test/worker-bundle/): code.tar.gz (git archive of the branch) and
models/ (sam3.1/, EdgeTAM-hf/, edgetam.pt, the RF-DETR .pth, the face models, gyroflow/), copied file for file. A worker that still has the models on disk
(FlashBoot) skips their download; the code is fetched again whenever the bundle changed.
"""
import os
import shutil
import sys
import tarfile
import time
import threading

try:
    from cloud.storage import client, settings
except ModuleNotFoundError:  # standalone /opt/boot.py in the worker image
    from storage import client, settings
from boto3.s3.transfer import TransferConfig

PREFIX = os.environ.get("BUNDLE_PREFIX", "cloud-test/worker-bundle/")
CODE, MT = "/opt/labprint", os.environ.get("MAC_TRACK_HOME", "/opt/mt")
_FINISH_LOCK = threading.Lock()


def fetch(s3, key, dst):
    s3.download_file(settings("bundle")["BUCKET"], PREFIX + key, dst,
                     Config=TransferConfig(max_concurrency=32, multipart_chunksize=64 << 20))


def gyroflow(d, home="/opt/gyroflow"):
    """Gyroflow's Linux build (models/gyroflow/Gyroflow-linux64.tar.gz in the bundle, the official release) unpacked
    once per tarball, for clip-on straightening (demo_live/mac/clipon_prep.sh finds it through GYROFLOW). It has no
    screen here, so Qt draws offscreen. Lens profiles are in models/gyroflow/lenses/ (LABPRINT_LENSES)."""
    tar = os.path.join(d, "Gyroflow-linux64.tar.gz")
    if not os.path.exists(tar):
        return
    mark = f"{os.path.getsize(tar)}"
    if not os.path.exists(f"{home}/.ready") or open(f"{home}/.ready").read() != mark:
        shutil.rmtree(home, ignore_errors=True)
        os.makedirs(home)
        with tarfile.open(tar) as t:
            t.extractall(home, filter="tar")   # the release's own symlinks between its libraries stay
        open(f"{home}/.ready", "w").write(mark)
    os.environ.setdefault("GYROFLOW", f"{home}/Gyroflow/gyroflow")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("LABPRINT_LENSES", os.path.join(d, "lenses"))


def main():
    t0 = time.monotonic()
    os.environ.pop('LABPRINT_MODELS_STAGED', None)
    os.environ.setdefault('LABPRINT_LAZY_MODELS', '1')
    s3 = client("bundle")
    os.makedirs(f"{MT}/models", exist_ok=True)
    if os.environ.get('LABPRINT_LAZY_MODELS', '0') != '1':
        try:
            from cloud.model_cache import prepare
        except ModuleNotFoundError:
            from model_cache import prepare
        import json
        print('model_staging: ' + json.dumps(prepare()), flush=True)
        os.environ['LABPRINT_MODELS_STAGED'] = '1'
    finish_models()
    t1 = time.monotonic()
    start_code(s3, t0, t1)


def finish_models():
    """Runtime links and tool extraction also run after lazy staging."""
    with _FINISH_LOCK:
        _finish_models()


def _finish_models():
    hoi = os.environ.get("HOI_HOME")
    if hoi and os.path.isdir(hoi) and os.path.exists(f"{MT}/models/hoidetr/hoidetr_weights.pth") \
            and not os.path.exists(f"{hoi}/hoidetr_weights.pth"):
        os.symlink(f"{MT}/models/hoidetr/hoidetr_weights.pth", f"{hoi}/hoidetr_weights.pth")
    gyroflow(f"{MT}/models/gyroflow")
    if os.path.isdir(CODE):
        os.makedirs(f'{CODE}/models', exist_ok=True)
        for name in os.listdir(f'{MT}/models'):
            if name.endswith('.onnx'):
                try:
                    os.symlink(f'{MT}/models/{name}', f'{CODE}/models/{name}')
                except FileExistsError:
                    pass


def start_code(s3, t0, t1):
    # the code bundle is checked every start: a worker revived by FlashBoot keeps its disk and would run old code
    tag = s3.head_object(Bucket=settings("bundle")["BUCKET"], Key=PREFIX + "code.tar.gz")["ETag"]
    if not os.path.exists(f"{CODE}/.ready") or open(f"{CODE}/.ready").read() != tag:
        shutil.rmtree(CODE, ignore_errors=True)
        fetch(s3, "code.tar.gz", "/tmp/code.tar.gz")
        os.makedirs(CODE, exist_ok=True)
        with tarfile.open("/tmp/code.tar.gz") as t:
            t.extractall(CODE, filter="data")
        os.remove("/tmp/code.tar.gz")
        os.makedirs(f"{CODE}/models", exist_ok=True)
        for f in os.listdir(f"{MT}/models"):
            if f.endswith(".onnx"):
                os.symlink(f"{MT}/models/{f}", f"{CODE}/models/{f}")
        open(f"{CODE}/.ready", "w").write(tag)
    t2 = time.monotonic()
    print(f"boot: models {t1 - t0:.1f}s, code {t2 - t1:.1f}s", flush=True)
    os.environ['LABPRINT_BOOT_MODELS_SECONDS'] = str(t1 - t0)
    os.environ['LABPRINT_BOOT_CODE_SECONDS'] = str(t2 - t1)
    os.environ['LABPRINT_BOOT_SECONDS'] = str(t2 - t0)
    # the face blur's models sit in subfolders (uniface/, mediapipe/, rtmlib/, siglip2-so400m/; labnotes/headfind.py),
    # which the links above do not cover; every top-level file linked into the code's models/ is here too
    os.environ.setdefault("LABPRINT_MODELS", f"{MT}/models")
    os.environ.setdefault("LABPRINT_COMMIT", open(f"{CODE}/COMMIT").read().strip() if os.path.exists(f"{CODE}/COMMIT") else "unknown")
    os.execv(sys.executable, [sys.executable, "-u", f"{CODE}/{handler_path()}"] + handler_args())


# A test endpoint may run a check instead of the job handler (docs/SPEED-1204.md). Only names on this list, and only
# when the endpoint's own env sets LABPRINT_TEST_HANDLER; the production endpoint never does, so it runs cloud/handler.py.
TEST_HANDLERS = {"blur_gpu_recall": ("scripts/blur_gpu_recall_check.py", ["serve"])}


def handler_path():
    name = os.environ.get("LABPRINT_TEST_HANDLER")
    if not name:
        return "cloud/handler.py"
    if name not in TEST_HANDLERS:
        raise SystemExit(f"boot: unknown LABPRINT_TEST_HANDLER {name!r}")
    return TEST_HANDLERS[name][0]


def handler_args():
    name = os.environ.get("LABPRINT_TEST_HANDLER")
    return list(TEST_HANDLERS[name][1]) if name else sys.argv[1:]


if __name__ == "__main__":
    main()
