"""Independent result and bundle credentials. Media never falls back to the bundle key."""
import os

FIELDS = ('ENDPOINT', 'BUCKET', 'ACCESS_KEY_ID', 'SECRET_ACCESS_KEY')


def settings(kind, env=None):
    env = os.environ if env is None else env
    if kind == 'media':
        return {k: env.get('MEDIA_R2_' + k, 'labprint-media' if k == 'BUCKET' else '') for k in FIELDS}
    if kind == 'bundle':
        return {k: env.get('BUNDLE_R2_' + k) or env.get('R2_' + k, '') for k in FIELDS}
    return {k: env.get('R2_' + k, '') for k in FIELDS}


def client(kind):
    import boto3
    from botocore.config import Config
    cfg = settings(kind)
    if not all(cfg.values()):
        raise ValueError(f'{kind} R2 settings incomplete')
    return boto3.client('s3', endpoint_url=cfg['ENDPOINT'], aws_access_key_id=cfg['ACCESS_KEY_ID'],
                        aws_secret_access_key=cfg['SECRET_ACCESS_KEY'], region_name='auto',
                        config=Config(retries={'max_attempts': 5, 'mode': 'standard'}))
