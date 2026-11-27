"""Load the upstream RCLM modules from an explicit source directory."""
import ast
import hashlib
import sys
import types
from pathlib import Path


def load_backend(cfg_dir):
    directory = Path(cfg_dir) / 'RNALM2'
    name = '_bpaa_rclm_' + hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:12]
    if name in sys.modules:
        return sys.modules[name].Model
    package = types.ModuleType(name)
    package.__path__ = [str(directory)]
    package.__package__ = name
    sys.modules[name] = package
    for stem in ['basic', 'EvoMSA', 'EvoPair', 'Evoformer', 'Model']:
        path = directory / (stem + '.py')
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in {'RNALM2', 'Models.DRfold2.cfg_95.RNALM2'}:
                node.module = name
                node.level = 0
        module = types.ModuleType(name + '.' + stem)
        module.__file__, module.__package__ = str(path), name
        sys.modules[module.__name__] = module
        setattr(package, stem, module)
        exec(compile(tree, str(path), 'exec'), module.__dict__)
    return package.Model
