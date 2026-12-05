"""Lightweight checks: no model downloads or ML dependencies required."""
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_data import extract_dataset
from train import inventory
from caption import generate_text


class ProjectChecks(unittest.TestCase):
    def test_syntax_and_notebook_evidence(self):
        for path in ROOT.glob('*.py'):
            ast.parse(path.read_text(), filename=str(path))
        clean = json.loads((ROOT / 'notebooks/Aircraft_Damage_Portfolio.ipynb').read_text())
        self.assertEqual(clean['nbformat'], 4)
        ids = [cell['id'] for cell in clean['cells']]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in clean['cells']:
            if cell['cell_type'] == 'code':
                ast.parse(cell['source'])
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
        evidence = json.loads((ROOT / 'reports/original_results.json').read_text())
        original = ROOT / evidence['source']
        self.assertEqual(hashlib.sha256(original.read_bytes()).hexdigest(), evidence['source_sha256'])
        self.assertEqual(evidence['evaluation']['evaluated_images'] + evidence['evaluation']['omitted_images'], 50)

    def test_safe_extraction_and_existing_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive, destination = Path(tmp)/'safe.tar', Path(tmp)/'new'
            with tarfile.open(archive, 'w') as tar:
                item = tarfile.TarInfo('dataset/train/crack/example.jpg')
                item.size = 3
                tar.addfile(item, io.BytesIO(b'abc'))
            extract_dataset(archive, destination)
            self.assertEqual((destination/'dataset/train/crack/example.jpg').read_bytes(), b'abc')
            with self.assertRaises(FileExistsError):
                extract_dataset(archive, destination)

    def test_reject_traversal_and_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, name in enumerate(('../escape', '/absolute', 'link')):
                archive, destination = Path(tmp)/f'{i}.tar', Path(tmp)/f'out{i}'
                with tarfile.open(archive, 'w') as tar:
                    item = tarfile.TarInfo(name)
                    if name == 'link':
                        item.type = tarfile.SYMTYPE
                        item.linkname = '../escape'
                    tar.addfile(item)
                with self.assertRaises(ValueError):
                    extract_dataset(archive, destination)
                self.assertFalse(destination.exists())

    def test_inventory_detects_cross_split_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            for split in ('train', 'valid', 'test'):
                for label in ('crack', 'dent'):
                    folder = data/split/label
                    folder.mkdir(parents=True)
                    (folder/'image.jpg').write_bytes(f'{split}-{label}'.encode())
            self.assertEqual(len(inventory(data)), 6)
            (data/'test/dent/image.jpg').write_bytes(b'train-dent')
            with self.assertRaisesRegex(ValueError, 'Exact duplicate'):
                inventory(data)
            (data/'test/dent/image.jpg').unlink()
            with self.assertRaisesRegex(ValueError, 'No images'):
                inventory(data)

    def test_caption_validation_and_mocked_generation(self):
        with self.assertRaises(ValueError):
            generate_text('missing.jpg', 'invalid', processor=None, blip_model=None)
        with self.assertRaises(FileNotFoundError):
            generate_text('missing.jpg', processor=None, blip_model=None)
        from contextlib import nullcontext
        class Image:
            def convert(self, mode):
                assert mode == 'RGB'
                return self
        class Inputs(dict):
            def to(self, device):
                assert device == 'cpu'
                return self
        class Processor:
            def __call__(self, **kwargs):
                assert kwargs['text'] == 'This is a detailed photo showing'
                return Inputs(pixel_values='image')
            def decode(self, tokens, skip_special_tokens):
                assert tokens == [1, 2] and skip_special_tokens
                return 'mocked text, not a real result'
        class Model:
            device = 'cpu'
            def eval(self):
                self.evaluated = True
            def generate(self, **kwargs):
                assert self.evaluated
                assert kwargs['max_new_tokens'] == 40 and kwargs['do_sample'] is False
                return [[1, 2]]
        modules = {'torch': types.SimpleNamespace(inference_mode=nullcontext),
                   'PIL': types.SimpleNamespace(Image=types.SimpleNamespace(open=lambda path: nullcontext(Image())))}
        with tempfile.NamedTemporaryFile() as image, patch.dict(sys.modules, modules):
            text = generate_text(image.name, 'summary', processor=Processor(), blip_model=Model())
            self.assertEqual(text, 'mocked text, not a real result')


if __name__ == '__main__':
    unittest.main()
