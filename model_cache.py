"""Bounded, revision-aware model staging. No model is deserialized here."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import time

try:
    from cloud.bake_models import destination
    from cloud.storage import client, settings
except ModuleNotFoundError:
    from bake_models import destination
    from storage import client, settings

_LOCK = threading.Lock()
_READY = False


def sync(s3, bucket, prefix, root, workers=4):
    """Stream at most four files, 8 MiB per thread; publish only complete files.

    Same-size replacements are detected by ETag. A failed transfer cannot
    replace a valid file or publish a successful manifest. One writer per root
    is required: do not point this writable cache at a shared network volume.
    """
    started = time.monotonic()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / 'downloaded-models.json'
    previous = {}
    for path in (root / 'baked-models.json', manifest_path):
        if path.exists():
            previous.update(json.loads(path.read_text()))
    rows = []
    for page in s3.get_paginator('list_objects_v2').paginate(Bucket=bucket, Prefix=prefix + 'models/'):
        for obj in page.get('Contents', []):
            rel = obj['Key'][len(prefix + 'models/'):]
            if rel and not rel.endswith('/'):
                rows.append((rel, obj, destination(rel, root)))
    if not rows:
        raise ValueError('empty model inventory')
    manifest = {rel: {'etag': obj['ETag'], 'size': obj['Size']} for rel, obj, _ in rows}

    def stage(row):
        rel, obj, dst = row
        if dst.exists() and dst.stat().st_size == obj['Size'] and previous.get(rel) == manifest[rel]:
            return 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        response = s3.get_object(Bucket=bucket, Key=obj['Key'], IfMatch=obj['ETag'])
        body = response['Body']
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dst.parent, suffix='.part', delete=False) as out:
                tmp = Path(out.name)
                for block in iter(lambda: body.read(8 << 20), b''):
                    out.write(block)
            if tmp.stat().st_size != obj['Size']:
                raise ValueError('model size changed during transfer')
            os.replace(tmp, dst)
            return obj['Size']
        finally:
            body.close()
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, min(int(workers), 4))) as pool:
        sizes = list(pool.map(stage, rows))
    tmp_manifest = manifest_path.with_suffix('.part')
    tmp_manifest.write_text(json.dumps(manifest, sort_keys=True))
    os.replace(tmp_manifest, manifest_path)
    return {'seconds': round(time.monotonic() - started, 3),
            'downloaded_bytes': sum(sizes), 'downloaded_files': sum(n > 0 for n in sizes),
            'reused_files': sum(n == 0 for n in sizes)}


def prepare():
    """Single-flight first-use staging, then reuse worker-local files across jobs."""
    global _READY
    with _LOCK:
        if _READY:
            return {'reused': True, 'downloaded_bytes': 0}
        result = sync(client('bundle'), settings('bundle')['BUCKET'],
                      os.environ.get('BUNDLE_PREFIX', 'cloud-test/worker-bundle/'),
                      os.environ.get('MAC_TRACK_HOME', '/opt/mt'),
                      int(os.environ.get('LABPRINT_MODEL_DOWNLOAD_WORKERS', '4')))
        _READY = True
        return result
