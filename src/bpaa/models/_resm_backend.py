"""resm backend model interface."""
from bpaa.paths import model_root, source_root, configured_path, project_root
import ast
from abc import ABC, abstractmethod
from copy import copy
import hashlib
import importlib.util
import logging
from pathlib import Path
import sys
import threading
import types
import numpy as np
import torch
from torch import nn
_LOCK = threading.RLock()

def _definitions(path, names, namespace):
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise RuntimeError(f'Missing native RESM inference definitions in {path}')
    tree = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)

def load_backend(source_path):
    source = Path(source_path).expanduser().resolve()
    required = ('model.py', 'modules.py', 'evo/tokenization.py', 'evo/tensor.py', 'rna_esm/constants.py', 'rna_esm/data.py', 'rna_esm/modules.py', 'rna_esm/multihead_attention.py', 'rna_esm/rotary_embedding.py', 'rna_esm/axial_attention.py')
    for filename in required:
        if not (source / filename).is_file():
            raise FileNotFoundError(f'RESM source missing: {source / filename}. See README.md.')
    name = '_bpaa_resm_' + hashlib.sha256(str(source).encode()).hexdigest()[:16]
    with _LOCK:
        if name in sys.modules:
            return sys.modules[name]
        package = types.ModuleType(name)
        package.__path__ = [str(source)]
        package.__package__ = name
        sys.modules[name] = package
        sub = types.ModuleType(name + '.rna_esm')
        sub.__path__ = [str(source / 'rna_esm')]
        sub.__package__ = sub.__name__
        sys.modules[sub.__name__] = sub

        class PrivateImports(ast.NodeTransformer):

            def visit_ImportFrom(self, node):
                if node.module and (node.module == 'rna_esm' or node.module.startswith('rna_esm.')):
                    node.module = name + '.' + node.module
                return node

        def module(relative):
            filename = source / (relative.replace('.', '/') + '.py')
            fullname = name + '.' + relative
            spec = importlib.util.spec_from_file_location(fullname, filename)
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[fullname] = loaded
            tree = PrivateImports().visit(ast.parse(filename.read_text(), filename=str(filename)))
            exec(compile(ast.fix_missing_locations(tree), str(filename), 'exec'), loaded.__dict__)
            return loaded
        try:
            constants = module('rna_esm.constants')
            data = module('rna_esm.data')
            module('rna_esm.rotary_embedding')
            module('rna_esm.multihead_attention')
            module('rna_esm.axial_attention')
            modules = module('rna_esm.modules')
            tensor = module('evo.tensor')
            namespace = package.__dict__
            namespace.update(torch=torch, nn=nn, np=np, copy=copy, ABC=ABC, abstractmethod=abstractmethod, logger=logging.getLogger(__name__), pl=types.SimpleNamespace(LightningModule=nn.Module), TransformerConfig=types.SimpleNamespace, OptimizerConfig=types.SimpleNamespace, esm2_TransformerLayer=modules.TransformerLayer, ESM1bLayerNorm=modules.ESM1bLayerNorm, esm2_RobertaLMHead=modules.RobertaLMHead, symmetrize=tensor.symmetrize, apc=tensor.apc)
            _definitions(source / 'evo/tokenization.py', {'Vocab', 'mapdict'}, namespace)
            _definitions(source / 'modules.py', {'ContactPredictionHead'}, namespace)
            _definitions(source / 'model.py', {'BaseProteinModel', 'ESM2'}, namespace)
            tokens = ['<cls>', '<pad>', '<eos>', '<unk>', *constants.proteinseq_toks['toks']]
            tokens.extend((f'<null_{i + 1}>' for i in range((8 - len(tokens) % 8) % 8)))
            tokens.append('<mask>')
            if len(tokens) != 33 or tokens[31:] != ['<null_1>', '<mask>']:
                raise RuntimeError('Unexpected RESM protein vocabulary')
            package.protein_vocab = package.Vocab(dict(zip(tokens, range(len(tokens)))), eos_token='<eos>', unk_token='<unk>', mask_token='<mask>')
            rna_alphabet = data.Alphabet.from_architecture('rna-esm')
            rna_vocab = package.Vocab.from_esm_alphabet(rna_alphabet)
            mapping = package.mapdict(package.protein_vocab, rna_vocab, {'A': 'K', 'U': 'D', 'C': 'N', 'G': 'Y'})
            package.rna_vocab = package.Vocab.from_esm_alphabet(rna_alphabet, mapping)
            package.source_path = str(source)
        except BaseException:
            for key in list(sys.modules):
                if key == name or key.startswith(name + '.'):
                    del sys.modules[key]
            raise
        return package
