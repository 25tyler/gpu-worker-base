"""Bounded, revision-aware model staging. No model is deserialized here."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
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

# RunPod model caching (https://docs.runpod.io/serverless/endpoints/model-caching): an endpoint whose model is set to
# our private Hugging Face repo gets the repo copied onto the host before the worker starts, unbilled, and mounted at
# HF_HUB below as models--<org>--<name>/snapshots/<commit>/. The repo holds the bundle's files at the same paths as R2
# <prefix>models/, plus CACHE_LIST: {"files": {rel: {"size", "sha256", "etags": [R2 ETags of identical copies]}}}.
# A cached file is used only when its size and the R2 ETag listed now both match; anything else (a model updated in
# R2 since the repo was made, no cache on this endpoint, a missing file) downloads from R2 exactly as before.
# Big files are linked, not copied: they are read in place from the host's cache. Small files (code, configs) are
# copied, so code that finds its neighbours through its own resolved path still sees the bundle's layout.
# LABPRINT_MODEL_CACHE=0 ignores the cache.
HF_HUB = '/runpod-volume/huggingface-cache/hub'
# where RunPod's model status reports the same copy (model-store/huggingface/<owner>/<repo>/<commit>); looked at second
MODEL_STORE = '/runpod/model-store/huggingface'
CACHE_LIST = 'labprint-models.json'
LINK_MIN = 64 << 20


def cached_snapshot(hub=None):
    """(snapshot folder, its file list) of the cached repo that carries CACHE_LIST, or (None, {})."""
    if os.environ.get('LABPRINT_MODEL_CACHE', '1') == '0':
        return None, {}
    hub = Path(hub or os.environ.get('LABPRINT_HF_HUB', HF_HUB))
    snaps = []
    try:
        for repo in sorted(hub.glob('models--*')):
            ref = repo / 'refs' / 'main'
            if ref.is_file():
                snaps.append(repo / 'snapshots' / ref.read_text().strip())
            if (repo / 'snapshots').is_dir():
                snaps += sorted((repo / 'snapshots').iterdir())
        snaps += sorted(Path(os.environ.get('LABPRINT_MODEL_STORE', MODEL_STORE)).glob('*/*/*'))
    except OSError:
        pass
    for snap in snaps:
        try:
            listing = json.loads((snap / CACHE_LIST).read_text())['files']
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(listing, dict):
            return snap, listing
    return None, {}


def _from_cache(cache, rel, obj, dst):
    """Put the cached copy of rel at dst when it is the same revision R2 lists now. True when done."""
    snap, listing = cache
    info = listing.get(rel) if snap is not None else None
    if not isinstance(info, dict) or info.get('size') != obj['Size'] or obj['ETag'] not in (info.get('etags') or ()):
        return False
    src = snap / rel
    try:
        if src.stat().st_size != obj['Size']:
            return False
        tmp = dst.with_name(dst.name + '.cache-part')
        tmp.unlink(missing_ok=True)
        if obj['Size'] >= LINK_MIN:
            os.symlink(src, tmp)
        else:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    except OSError as e:
        print('model cache: %s not used (%s); downloading it' % (rel, type(e).__name__), flush=True)
        return False
    return True


def _plan(s3, bucket, prefix, root):
    """The inventory, every destination checked before any GET, and the manifest of files already staged."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    previous = {}
    for path in (root / 'baked-models.json', root / 'downloaded-models.json'):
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
    return rows, manifest, previous


# A big file comes down as several byte ranges at once (AWS's documented byte-range fetch pattern): one stream from
# R2 ran at about 55 MB/s on the test worker, so the 4.5 GB SigLIP2 file alone held the first part for 80 s. Every
# range is asked for with the file's ETag (IfMatch), so all of them come from the same revision.
# LABPRINT_MODEL_RANGE_STREAMS=1 goes back to one stream per file.
RANGE_MIN = 256 << 20
RANGE_BYTES = 64 << 20


def _ranged(s3, bucket, obj, path, streams):
    size = obj['Size']
    fd = os.open(path, os.O_WRONLY)
    try:
        os.ftruncate(fd, size)

        def part(start):
            end = min(start + RANGE_BYTES, size) - 1
            body = s3.get_object(Bucket=bucket, Key=obj['Key'], IfMatch=obj['ETag'], Range=f'bytes={start}-{end}')['Body']
            pos = start
            try:
                for block in iter(lambda: body.read(8 << 20), b''):
                    os.pwrite(fd, block, pos)
                    pos += len(block)
            finally:
                body.close()
            if pos != end + 1:
                raise ValueError('model size changed during transfer')

        with ThreadPoolExecutor(max_workers=streams) as pool:
            list(pool.map(part, range(0, size, RANGE_BYTES)))
    finally:
        os.close(fd)


def _stage_rows(s3, bucket, rows, manifest, previous, workers, cache=(None, {}), hits=None):
    streams = max(1, min(int(os.environ.get('LABPRINT_MODEL_RANGE_STREAMS', '8')), 16))

    def stage(row):
        rel, obj, dst = row
        if dst.exists() and dst.stat().st_size == obj['Size'] and previous.get(rel) == manifest[rel]:
            return 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        if _from_cache(cache, rel, obj, dst):
            if hits is not None:
                hits.append(obj['Size'])
            return 0
        if streams > 1 and obj['Size'] >= RANGE_MIN:
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(dir=dst.parent, suffix='.part', delete=False) as out:
                    tmp = Path(out.name)
                _ranged(s3, bucket, obj, tmp, streams)
                if tmp.stat().st_size != obj['Size']:
                    raise ValueError('model size changed during transfer')
                os.replace(tmp, dst)
                return obj['Size']
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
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
        return list(pool.map(stage, rows))


def _publish(root, manifest):
    manifest_path = Path(root) / 'downloaded-models.json'
    tmp_manifest = manifest_path.with_suffix('.part')
    tmp_manifest.write_text(json.dumps(manifest, sort_keys=True))
    os.replace(tmp_manifest, manifest_path)


def _summary(started, sizes, hits=()):
    return {'seconds': round(time.monotonic() - started, 3),
            'downloaded_bytes': sum(sizes), 'downloaded_files': sum(n > 0 for n in sizes),
            'reused_files': sum(n == 0 for n in sizes) - len(hits),
            'cached_files': len(hits), 'cached_bytes': sum(hits)}


def _cache():
    cache = cached_snapshot()
    if cache[0] is not None:
        print('model cache: %s lists %d files' % (cache[0], len(cache[1])), flush=True)
    return cache


def sync(s3, bucket, prefix, root, workers=4):
    """Stream at most four files, 8 MiB per thread; publish only complete files.

    Same-size replacements are detected by ETag. A failed transfer cannot
    replace a valid file or publish a successful manifest. One writer per root
    is required: do not point this writable cache at a shared network volume.
    """
    started = time.monotonic()
    rows, manifest, previous = _plan(s3, bucket, prefix, root)
    hits = []
    sizes = _stage_rows(s3, bucket, rows, manifest, previous, workers, _cache(), hits)
    _publish(root, manifest)
    return _summary(started, sizes, hits)


# The big weights that no step opens before the tracker has finished: the local readers (vlm/: Qwen3.5-4B, GLM-OCR,
# name vote and agreed text), HOI-DETR (held objects, transfers) and MoGe-2 (the events step's depth). Together about
# 16 of the bundle's 25 GB. Their folders' small files (configs, tokenizers, code) stay in the first part, so every
# folder exists when the job's settings are worked out.
LATE_DIRS = ('vlm/', 'hoidetr/', 'moge-2-vitl-normal/')
LATE_MIN_BYTES = 64 << 20


def late(rel, size):
    return rel.startswith(LATE_DIRS) and size >= LATE_MIN_BYTES


def sync_overlapped(s3, bucket, prefix, root, workers=4, gate=None, after=None, ready=None):
    """sync(), in two parts: every file but the late weights now, the late weights on a thread that returns at once.

    The chain starts after the first part; lean.sh waits at `gate` (models_ready) before the first step that opens
    a late file. `ready` (the runtime links and tool unpacking) runs after the first part and before the thread
    starts, so it doesn't compete with the late download for the disk (on a fresh test worker, unpacking Gyroflow
    beside a full-speed download took 32 s instead of 1 s). When the thread ends it calls `after` (the links that
    need a late file), then writes the full manifest and
    `gate`.ok, or `gate`.err on any failure (no manifest is written then, as with a failed sync()). The files are
    the same files sync() writes, checked the same way; only the order and the waiting point change.
    Returns (first part's summary, set of late destinations still being fetched, the thread).
    """
    started = time.monotonic()
    rows, manifest, previous = _plan(s3, bucket, prefix, root)
    gate = Path(gate or Path(root) / 'late-models')
    for suffix in ('.ok', '.err'):
        gate.with_name(gate.name + suffix).unlink(missing_ok=True)
    early = [r for r in rows if not late(r[0], r[1]['Size'])]
    rest = [r for r in rows if late(r[0], r[1]['Size'])]
    cache, hits = _cache(), []
    sizes = _stage_rows(s3, bucket, early, manifest, previous, workers, cache, hits)
    first = _summary(started, sizes, hits)
    first['late_files'] = len(rest)
    first['late_bytes'] = sum(r[1]['Size'] for r in rest)
    pending = {str(r[2]) for r in rest}
    if ready:
        ready()

    def finish():
        t = time.monotonic()
        try:
            late_hits = []
            late_sizes = _stage_rows(s3, bucket, rest, manifest, previous, workers, cache, late_hits)
            if after:
                after()
            _publish(root, manifest)
            info = _summary(t, late_sizes, late_hits)
            info['ended_after_s'] = round(time.monotonic() - started, 3)
            ok = gate.with_name(gate.name + '.ok')
            ok.with_suffix('.part').write_text(json.dumps(info))
            os.replace(ok.with_suffix('.part'), ok)
        except Exception as e:   # the waiting chain fails at models_ready; the worker log says why
            gate.with_name(gate.name + '.err').write_text(repr(e)[:400])
            print('late model staging failed: ' + repr(e)[:400], flush=True)
        finally:
            pending.clear()

    thread = threading.Thread(target=finish, name='late-models', daemon=True)
    thread.start()
    return first, pending, thread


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


_PENDING = set()
_THREAD = None


def pending(path):
    """True while `path` is a late weight file the background part is still fetching (sync_overlapped)."""
    return str(path) in _PENDING


def prepare_overlapped(after=None, ready=None):
    """prepare(), but the late weights arrive while the chain runs (LABPRINT_STAGE_OVERLAP, on by default).

    Sets LABPRINT_MODELS_GATE for the chain. A failed late part leaves the worker unready, so the next job stages
    again; the job that saw it fails at lean.sh's models_ready."""
    global _READY, _PENDING, _THREAD
    with _LOCK:
        root = os.environ.get('MAC_TRACK_HOME', '/opt/mt')
        gate = os.path.join(root, 'late-models')
        if _READY or (_THREAD is not None and _THREAD.is_alive()):
            if not os.path.exists(gate + '.err'):
                os.environ['LABPRINT_MODELS_GATE'] = gate
                return {'reused': True, 'downloaded_bytes': 0, 'late_pending': bool(_PENDING)}
        first, _PENDING, _THREAD = sync_overlapped(
            client('bundle'), settings('bundle')['BUCKET'],
            os.environ.get('BUNDLE_PREFIX', 'cloud-test/worker-bundle/'), root,
            int(os.environ.get('LABPRINT_MODEL_DOWNLOAD_WORKERS', '4')), gate, after, ready)
        os.environ['LABPRINT_MODELS_GATE'] = gate
        _READY = True

        def watch(thread=_THREAD):
            global _READY
            thread.join()
            if os.path.exists(gate + '.err'):
                with _LOCK:
                    _READY = False
        threading.Thread(target=watch, daemon=True).start()
        return first
