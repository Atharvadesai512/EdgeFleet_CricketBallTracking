"""Guards for COCO warm-start training and reproducible GPU inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import ast
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from data_prep.prepare_coco_training import counts, digest, notebook, verify_export
from data_prep.train_ball_yolo26 import ball_class_name, train


class CocoTrainingPackageTests(unittest.TestCase):
    def package(self, root, overlap=False):
        dataset = root / 'ball_dataset'
        dataset.mkdir()
        rows = [{'split': role, 'kind': 'ball', 'source_key': role,
                 'group': 'same-match' if overlap else role + '-match'} for role in ('train', 'val')]
        (dataset / 'annotations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
        (dataset / 'split.json').write_text(json.dumps({'ready': True, 'mode': 'locked_source_groups'}))
        (dataset / 'base_yolo26s.pt').write_bytes(b'fixed-coco-seed')
        (dataset / 'train_ball_yolo26.py').write_text('raise RuntimeError("Training must not run during verification")')
        protocol = {'counts': counts(rows), 'files': {p.name: digest(p) for p in dataset.iterdir()}}
        (dataset / 'training_package.json').write_text(json.dumps(protocol))
        return dataset, digest(dataset / 'training_package.json')

    def test_seed_class_name_preserves_coco_and_existing_custom_classifiers(self):
        self.assertEqual(ball_class_name({0: 'person', 32: 'sports ball'}), 'sports ball')
        self.assertEqual(ball_class_name({0: 'ball'}), 'ball')
        with self.assertRaisesRegex(ValueError, 'no ball'):
            ball_class_name({0: 'person'})

    def test_swapping_seed_after_packaging_is_rejected(self):
        with TemporaryDirectory() as folder:
            dataset, fingerprint = self.package(Path(folder))
            verify_export(dataset, fingerprint)
            (dataset / 'base_yolo26s.pt').write_bytes(b'wrong-friend-checkpoint')
            with self.assertRaisesRegex(ValueError, 'fingerprint mismatch: base_yolo26s.pt'):
                verify_export(dataset, fingerprint)

    def test_old_package_and_same_session_validation_are_rejected(self):
        with TemporaryDirectory() as folder:
            dataset, fingerprint = self.package(Path(folder), overlap=True)
            with self.assertRaisesRegex(ValueError, 'Wrong training package'):
                verify_export(dataset, '0' * 64)
            with self.assertRaisesRegex(ValueError, 'share a recording session'):
                verify_export(dataset, fingerprint)

    def test_notebook_loads_and_verifies_unpacked_kaggle_input(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            inputs = root / 'input'
            inputs.mkdir()
            dataset, fingerprint = self.package(inputs)
            document = notebook(fingerprint)
            for cell in document['cells']:
                if cell['cell_type'] == 'code':
                    code = ''.join(cell['source'])
                    ast.parse('\n'.join(line for line in code.splitlines() if not line.startswith('%')))
            load = document['cells'][3]['source'].replace("'/kaggle/input'", repr(str(inputs)))
            load = load.replace("'/kaggle/working'", repr(str(root / 'working')))
            state = {}
            exec(compile(load, '<kaggle input cell>', 'exec'), state)
            self.assertEqual(state['protocol']['counts']['train']['ball'], 1)
            self.assertNotEqual(state['dataset'], dataset)
            # CUDA is checked again before any uploaded training module is imported.
            training_cell = document['cells'][4]['source']
            with patch('torch.cuda.is_available', return_value=False):
                with self.assertRaisesRegex(AssertionError, 'GPU unavailable'):
                    exec(compile(training_cell, '<kaggle training cell>', 'exec'), state)

    def test_trainer_passes_original_class_name_and_records_seed_fingerprint(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / 'dataset'
            for name in ('images/train', 'labels/train', 'images/val'):
                (dataset / name).mkdir(parents=True)
            cv2.imwrite(str(dataset / 'images/train/a.jpg'), np.zeros((48, 64, 3), np.uint8))
            (dataset / 'labels/train/a.txt').write_text('0 .5 .5 .1 .1\n')
            (dataset / 'split.json').write_text(json.dumps({'ready': True, 'train': 1, 'val': 1, 'message': 'fixed'}))
            (dataset / 'annotations.jsonl').write_text('\n'.join(json.dumps(
                {'split': role, 'source_key': role, 'group': role}) for role in ('train', 'val')))
            weights = root / 'seed.pt'
            weights.write_bytes(b'coco-base')
            output = root / 'runs/candidate'
            model = Mock(names={32: 'sports ball'})

            def trained(**kwargs):
                import yaml
                configuration = yaml.safe_load(Path(kwargs['data']).read_text())
                self.assertEqual(configuration['names'], {0: 'sports ball'})
                (output / 'weights').mkdir(parents=True)

            model.train.side_effect = trained
            with patch('ultralytics.YOLO', return_value=model):
                train(dataset, str(weights), output, device='cpu', epochs=1, small_ball_crops=False)
            lineage = json.loads((output / 'weights/best.training.json').read_text())
            self.assertEqual(lineage['class_name'], 'sports ball')
            self.assertEqual(lineage['starting_checkpoint_sha256'], hashlib.sha256(b'coco-base').hexdigest())
            self.assertEqual(lineage['training_source_keys'], ['train'])


if __name__ == '__main__':
    unittest.main()
