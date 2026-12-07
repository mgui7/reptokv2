"""Load the pinned upstream FD implementation without changing its numerics."""
import ast
import hashlib
import json
from pathlib import Path
import sys

UPSTREAM = Path(__file__).resolve().parents[1] / 'third_party' / 'fd_loss'


def verify_upstream():
    manifest = json.loads((UPSTREAM / 'UPSTREAM.json').read_text())
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Pinned upstream FD source has changed: {name}')
    def function_source(path):
        text = path.read_text()
        node = next(n for n in ast.parse(text).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'get_fd_train_step')
        return ast.get_source_segment(text, node)
    if function_source(UPSTREAM / 'main_fd.py') != function_source(UPSTREAM / 'train_step.py'):
        raise RuntimeError('FD train step differs from the pinned official function.')
    return manifest


def enable_upstream():
    manifest = verify_upstream()
    # Upstream uses absolute frechet_distance.* / utils.* imports. Refuse an
    # existing foreign package rather than silently mixing implementations.
    for name in ('frechet_distance', 'utils', 'train_step'):
        module = sys.modules.get(name)
        if module is not None:
            locations = list(getattr(module, '__path__', []))
            if getattr(module, '__file__', None):
                locations.append(module.__file__)
            if not locations or any(not Path(p).resolve().is_relative_to(UPSTREAM)
                                    for p in locations):
                raise RuntimeError(f'Conflicting upstream package name: {name}')
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    return manifest
