"""Repository-relative resource paths."""
import os
from pathlib import Path


def project_root():
    if os.environ.get('BPAA_ROOT'):
        return Path(os.environ['BPAA_ROOT']).expanduser().resolve()
    source = Path(__file__).resolve().parents[2]
    if (source / 'pyproject.toml').is_file():
        return source
    for path in (Path.cwd(), *Path.cwd().parents):
        if (path / 'MODEL_SOURCES.csv').is_file():
            return path
    return Path.cwd()


def configured_path(variable, default):
    path = Path(os.environ.get(variable, default)).expanduser()
    return path if path.is_absolute() else project_root() / path


def model_root(name=None):
    root = configured_path('BPAA_MODEL_ROOT', 'weights/public')
    return root / name if name else root


def source_root(name=None):
    root = configured_path('BPAA_SOURCE_ROOT', 'external')
    return root / name if name else root


def checkpoint_root():
    return configured_path('BPAA_IN_HOUSE_ROOT', 'weights/in_house')


def resolve_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else project_root() / path
