"""Small, offline checks for public-data isolation and curriculum wiring."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from data_prep.prepare_coco_training import curriculum_notebook
from data_prep.public_ball_dataset import prepare_public_ball_dataset
from data_prep.train_ball_yolo26 import train_public_stage, train


def image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((80, 100, 3), dtype=np.uint8))


class PublicCurriculumTests(unittest.TestCase):
    def public_source(self, root):
        root.mkdir()
        (root / 'data.yaml').write_text(yaml.safe_dump({
            'train': 'images/train', 'val': 'images/val',
            'names': {0: 'person', 1: 'cricket ball'}}))
        labels = root / 'labels/train'
        labels.mkdir(parents=True)
        for stem, label in {
            'valid': '0 .2 .2 .1 .1\n1 .5 .5 .05 .05\n',
            'oversize': '1 .5 .5 .8 .8\n',
            'invalid': '1 .5 .5 .05 .05\n1 NaN .5 .05 .05\n',
            'other': '0 .5 .5 .05 .05\n',
        }.items():
            image(root / 'images/train' / (stem + '.jpg'))
            (labels / (stem + '.txt')).write_text(label)
        image(root / 'images/val' / 'unseen.jpg')
        (root / 'labels/val').mkdir(parents=True)
        (root / 'labels/val/unseen.txt').write_text('1 .5 .5 .05 .05\n')

    def test_public_audit_remaps_ball_and_excludes_public_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / 'source', root / 'output'
            self.public_source(source)
            before = (source / 'labels/train/valid.txt').read_bytes()
            manifest = prepare_public_ball_dataset(source, output)
            self.assertEqual(manifest['source_ball_class_id'], 1)
            self.assertEqual(manifest['counts']['scanned_images'], 4)
            self.assertEqual(manifest['counts']['kept_images'], 1)
            self.assertEqual(manifest['counts']['dropped_invalid_label_or_image'], 2)
            self.assertEqual(manifest['counts']['dropped_no_ball_label'], 1)
            self.assertEqual(len(list((output / 'images/train').iterdir())), 1)
            self.assertEqual(len(list((output / 'labels/train').iterdir())), 1)
            label = next((output / 'labels/train').iterdir()).read_text()
            self.assertEqual(len(label.splitlines()), 1)
            self.assertTrue(label.startswith('0 '))
            self.assertFalse((output / 'images/val').exists())
            self.assertEqual((source / 'labels/train/valid.txt').read_bytes(), before)

    def test_ambiguous_class_and_nested_output_are_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source'
            self.public_source(source)
            (source / 'data.yaml').write_text(yaml.safe_dump({
                'train': 'images/train', 'names': ['ball', 'sports ball']}))
            with self.assertRaisesRegex(ValueError, 'exactly one ball class'):
                prepare_public_ball_dataset(source, root / 'out')
            with self.assertRaisesRegex(ValueError, 'outside'):
                prepare_public_ball_dataset(source, source / 'derived', ball_class_id=1)

    def test_labelimg_export_without_yaml_uses_classes_file_and_train_only(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, output = root / 'cricket_ball_data', root / 'normalized'
            image(source / 'train/images/ball.jpg')
            image(source / 'valid/images/held_out.jpg')
            (source / 'train/labels').mkdir(parents=True)
            (source / 'valid/labels').mkdir(parents=True)
            (source / 'test/labels').mkdir(parents=True)
            (source / 'train/labels/ball.txt').write_text('0 .5 .5 .05 .05\n')
            (source / 'valid/labels/held_out.txt').write_text('0 .5 .5 .05 .05\n')
            (source / 'test/labels/classes.txt').write_text('cricket_ball\n')
            manifest = prepare_public_ball_dataset(source, output)
            self.assertEqual(manifest['source_class_map']['kind'], 'classes.txt')
            self.assertEqual(manifest['source_ball_class_id'], 0)
            self.assertEqual(manifest['counts']['scanned_images'], 1)
            self.assertEqual(manifest['counts']['kept_images'], 1)
            self.assertFalse((output / 'images/val').exists())

    def test_notebook_is_syntactic_and_requires_public_license_and_gpu(self):
        doc = curriculum_notebook('a' * 64)
        self.assertEqual(doc['metadata']['ball_training_round'], 'public_then_turf')
        code = [c['source'] for c in doc['cells'] if c['cell_type'] == 'code']
        for source in code:
            ast.parse('\n'.join(line for line in source.splitlines()
                                if not line.startswith('%')))
        self.assertIn('verify_export(dataset, EXPECTED_PROTOCOL_SHA256)', code[2])
        self.assertIn('PUBLIC_LICENSE', code[3])
        self.assertIn('train_public_stage(', code[4])
        self.assertIn('torch.cuda.is_available()', code[4])
        self.assertIn('training.train(dataset, str(stage1_weights)', code[5])
        self.assertIn("'promotion_allowed': False", code[6])
        self.assertIn("('coco_round4', dataset / 'round4_reference.pt')", code[6])

    def test_stage1_uses_only_public_training_and_turf_validation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, public, turf = root / 'source', root / 'public', root / 'turf'
            self.public_source(source)
            manifest = prepare_public_ball_dataset(source, public)
            manifest['source_license'] = 'Verified by dataset owner'
            (public / 'public_manifest.json').write_text(json.dumps(manifest))
            image(turf / 'images/val/phoenix.jpg')
            cv2.imwrite(str(turf / 'images/val/phoenix.jpg'),
                        np.full((80, 100, 3), 200, dtype=np.uint8))
            (turf / 'split.json').write_text(json.dumps({
                'ready': True, 'mode': 'locked_source_groups', 'train': 1, 'val': 1}))
            (turf / 'annotations.jsonl').write_text('\n'.join(json.dumps(r) for r in (
                {'split': 'train', 'source_key': 'turf', 'group': 'turf'},
                {'split': 'val', 'source_key': 'phoenix', 'group': 'phoenix'})))
            seed = root / 'seed.pt'
            seed.write_bytes(b'coco')
            output = root / 'runs/public_stage'
            model = Mock(names={0: 'person', 32: 'sports ball'})

            def trained(**kwargs):
                config = yaml.safe_load(Path(kwargs['data']).read_text())
                self.assertEqual(Path(config['train']), public / 'images/train')
                self.assertEqual(Path(config['val']), turf / 'images/val')
                self.assertEqual(config['names'], {0: 'sports ball'})
                self.assertEqual(kwargs['imgsz'], 960)
                (output / 'weights').mkdir(parents=True)
                (output / 'weights/best.pt').write_bytes(b'public')

            model.train.side_effect = trained
            with patch('ultralytics.YOLO', return_value=model), \
                 patch('torch.cuda.is_available', return_value=True):
                best = train_public_stage(public, turf, str(seed), output)
            lineage = json.loads(best.with_suffix('.training.json').read_text())
            self.assertEqual(lineage['public_dataset_fingerprint'], manifest['fingerprint_sha256'])
            self.assertEqual(lineage['training_groups'], [])
            self.assertEqual(lineage['validation_snapshot'], 'turf')
            self.assertFalse((turf / 'images/train').exists())

    def test_stage2_lower_rate_and_public_lineage_without_mixing_images(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            turf = root / 'turf'
            image(turf / 'images/train/turf.jpg')
            image(turf / 'images/val/phoenix.jpg')
            (turf / 'labels/train').mkdir(parents=True)
            (turf / 'labels/train/turf.txt').write_text('0 .5 .5 .05 .05\n')
            (turf / 'split.json').write_text(json.dumps({'ready': True, 'mode': 'locked_source_groups',
                'train': 1, 'val': 1, 'message': 'fixed'}))
            (turf / 'annotations.jsonl').write_text('\n'.join(json.dumps(r) for r in (
                {'split': 'train', 'source_key': 'turf', 'group': 'turf'},
                {'split': 'val', 'source_key': 'phoenix', 'group': 'phoenix'})))
            weights = root / 'public_best.pt'
            weights.write_bytes(b'public stage 1')
            weights.with_suffix('.training.json').write_text(json.dumps({
                'stage': 'public_cricket_pretrain', 'public_dataset_fingerprint': 'abc',
                'training_source_keys': [], 'training_groups': []}))
            output = root / 'runs/turf_stage'
            model = Mock(names={0: 'sports ball'})

            def trained(**kwargs):
                config = yaml.safe_load(Path(kwargs['data']).read_text())
                self.assertEqual(Path(config['path']), turf)
                self.assertEqual(config['val'], 'images/val')
                self.assertEqual(kwargs['lr0'], .0001)
                self.assertEqual(kwargs['warmup_bias_lr'], 0.0)
                self.assertEqual(kwargs['imgsz'], 960)
                (output / 'weights').mkdir(parents=True)

            model.train.side_effect = trained
            with patch('ultralytics.YOLO', return_value=model):
                train(turf, str(weights), output, device='cpu', epochs=1,
                      small_ball_crops=False, lr0=.0001)
            lineage = json.loads((output / 'weights/best.training.json').read_text())
            self.assertEqual(lineage['starting_lineage']['public_dataset_fingerprint'], 'abc')
            self.assertEqual(lineage['training_groups'], ['turf'])
            self.assertEqual(lineage['learning_rate'], .0001)


if __name__ == '__main__':
    unittest.main()
