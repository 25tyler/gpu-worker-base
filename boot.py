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

import boto3
from boto3.s3.transfer import TransferConfig

PREFIX = os.environ.get("BUNDLE_PREFIX", "cloud-test/worker-bundle/")
CODE, MT = "/opt/labprint", os.environ.get("MAC_TRACK_HOME", "/opt/mt")


def fetch(s3, key, dst):
    s3.download_file(os.environ["R2_BUCKET"], PREFIX + key, dst,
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
    t0 = time.time()
    s3 = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                      aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto")
    # every start lists models/ and fetches any file this disk lacks (or has at another size), so a worker revived by
    # FlashBoot also picks up a model added to the bundle later (HOI-DETR's weights, Nov 26)
    bucket = os.environ["R2_BUCKET"]
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=PREFIX + "models/"):
        for o in page.get("Contents", []):
            rel = o["Key"][len(PREFIX) + len("models/"):]
            if not rel or rel.endswith("/"):
                continue
            dst = f"{MT}/EdgeTAM/checkpoints/edgetam.pt" if rel == "edgetam.pt" else f"{MT}/models/{rel}"
            if os.path.exists(dst) and os.path.getsize(dst) == o["Size"]:
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            fetch(s3, "models/" + rel, dst + ".part")
            os.replace(dst + ".part", dst)
    hoi = os.environ.get("HOI_HOME")
    if hoi and os.path.isdir(hoi) and os.path.exists(f"{MT}/models/hoidetr/hoidetr_weights.pth") \
            and not os.path.exists(f"{hoi}/hoidetr_weights.pth"):
        os.symlink(f"{MT}/models/hoidetr/hoidetr_weights.pth", f"{hoi}/hoidetr_weights.pth")
    gyroflow(f"{MT}/models/gyroflow")
    t1 = time.time()
    # the code bundle is checked every start: a worker revived by FlashBoot keeps its disk and would run old code
    tag = s3.head_object(Bucket=os.environ["R2_BUCKET"], Key=PREFIX + "code.tar.gz")["ETag"]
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
    print(f"boot: models {t1 - t0:.1f}s, code {time.time() - t1:.1f}s", flush=True)
    # the face blur's models sit in subfolders (uniface/, mediapipe/, rtmlib/, siglip2-so400m/; labnotes/headfind.py),
    # which the links above do not cover; every top-level file linked into the code's models/ is here too
    os.environ.setdefault("LABPRINT_MODELS", f"{MT}/models")
    os.environ.setdefault("LABPRINT_COMMIT", open(f"{CODE}/COMMIT").read().strip() if os.path.exists(f"{CODE}/COMMIT") else "unknown")
    os.execv(sys.executable, [sys.executable, "-u", f"{CODE}/cloud/handler.py"] + sys.argv[1:])


if __name__ == "__main__":
    main()
