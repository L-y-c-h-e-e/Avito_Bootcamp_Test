import json
from pathlib import Path
from uuid import uuid4
from omegaconf import OmegaConf
from src.data.events import build_events
from src.data.features import build_features
from src.data.targets import build_targets

ROOT = Path(__file__).resolve().parents[2]

def check(directory, files, signature):
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None

    ready = all((directory / file).is_file() and (directory / file).stat().st_size > 0 for file in files)

    if isinstance(manifest, dict) and manifest.get("signature") == signature and manifest.get("generation") and ready:
        return manifest

    return None


def run(cfg, directory, files, signature, build):
    if check(directory, files, signature) and not cfg.force:
        return False

    (directory / "manifest.json").unlink(missing_ok=True)
    build(cfg)

    if not all((directory / file).is_file() and (directory / file).stat().st_size > 0 for file in files):
        raise RuntimeError(f"Не все файлы созданы: {directory}")

    manifest = {"signature": signature, "generation": uuid4().hex}
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))

    return True


def features_info(cfg):
    directory = ROOT / cfg.output_root / "features"
    files = ['users.parquet', 'items.parquet']
    files += [f'catalog_{split}.parquet' for split in ('train', 'val', 'test')]
    raw_dir = ROOT / cfg.dataset.raw_dir
    sources = {}
    for name in ('history', 'catalog', 'requests', 'requests_extra'):
        stat = (raw_dir / f"{name}.parquet").stat()
        sources[name] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    signature = {
        'dataset': OmegaConf.to_container(cfg.dataset, resolve=True),
        'cutoffs': {split: get_split(cfg, split) for split in ('train', 'val', 'test')},
        'sources': sources,
    }
    return directory, files, signature


def get_split(cfg, split):
    return OmegaConf.to_container(cfg.split[split], resolve=True)


def ensure_features(cfg):
    directory, files, signature = features_info(cfg)
    return run(cfg, directory, files, signature, build_features)


def events_info(cfg):
    features_dir, features_files, features_signature = features_info(cfg)
    features = check(features_dir, features_files, features_signature)
    if not features:
        raise RuntimeError("Признаки не созданы: stage=build_features")

    directory = ROOT / cfg.output_root / "events"
    files = [f'{split}_events.parquet' for split in ('train', 'val', 'test')]
    signature = {
        'features_generation': features['generation'],
    }
    return directory, files, signature


def ensure_events(cfg):
    features_dir, features_files, features_signature = features_info(cfg)
    if not check(features_dir, features_files, features_signature):
        ensure_features(cfg)

    directory, files, signature = events_info(cfg)
    return run(cfg, directory, files, signature, build_events)


def targets_info(cfg):
    events_dir, events_files, events_signature = events_info(cfg)
    events = check(events_dir, events_files, events_signature)
    if not events:
        raise RuntimeError("Не создан events: stage=build_events")

    directory = ROOT / cfg.output_root / "targets"
    files = [f'{split}_requests.parquet' for split in ('train', 'val', 'test')]
    files += [f'{split}_targets.parquet' for split in ('train', 'val')]
    signature = {
        'events_generation': events['generation'],
        'split': OmegaConf.to_container(cfg.split, resolve=True),
    }
    return directory, files, signature


def ensure_targets(cfg):
    directory, files, signature = targets_info(cfg)
    return run(cfg, directory, files, signature, build_targets)
