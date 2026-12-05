"""Stream a pinned, models-only R2 inventory into an image; never fetch code/media."""
import json
import os
from pathlib import Path, PurePosixPath


def destination(rel, root):
    parts = PurePosixPath(rel).parts
    if not parts or rel.startswith('/') or any(p in ('', '.', '..') for p in rel.split('/')):
        raise ValueError('unsafe model path')
    if any(p.lower().startswith('gt') or 'labprintpilot' in p.lower() for p in parts):
        raise ValueError('prohibited model path')
    if Path(rel).suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}:
        raise ValueError('video is not a model')
    return Path(root) / ('EdgeTAM/checkpoints/edgetam.pt' if rel == 'edgetam.pt' else 'models/' + rel)


def bake(s3, inventory, root):
    if inventory['bucket'] != 'labprint-worker':
        raise ValueError('only the worker bundle is allowed')
    prefix = inventory['prefix']
    if prefix != 'cloud-test/worker-bundle/models/':
        raise ValueError('only the approved model prefix is allowed')
    entries = inventory['objects']
    # Validate the whole inventory before making any request.
    targets = [(o, destination(o['path'], root)) for o in entries]
    manifest = {}
    for obj, dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        response = s3.get_object(Bucket=inventory['bucket'], Key=prefix + obj['path'], IfMatch=obj['etag'])
        body = response['Body']
        try:
            with open(str(dst) + '.part', 'wb') as f:
                for block in iter(lambda: body.read(8 << 20), b''):
                    f.write(block)
        finally:
            body.close()
        if os.path.getsize(str(dst) + '.part') != obj['size']:
            raise ValueError('model size changed during build')
        os.replace(str(dst) + '.part', dst)
        manifest[obj['path']] = {'etag': obj['etag'], 'size': obj['size']}
    Path(root, 'baked-models.json').write_text(json.dumps(manifest, sort_keys=True))


if __name__ == '__main__':
    import boto3
    # BuildKit secret mount, never a build argument or image layer.
    cfg = json.loads(Path('/run/secrets/bundle').read_text())
    s3 = boto3.client('s3', endpoint_url=cfg['ENDPOINT'], aws_access_key_id=cfg['ACCESS_KEY_ID'],
                      aws_secret_access_key=cfg['SECRET_ACCESS_KEY'], region_name='auto')
    bake(s3, json.loads(Path('/opt/model-inventory.json').read_text()), '/opt/mt')
