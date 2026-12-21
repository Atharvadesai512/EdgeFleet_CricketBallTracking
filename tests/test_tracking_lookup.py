import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from backend.server import latest_ball_tracking


class TrackingLookupTests(unittest.TestCase):
    def test_latest_ignores_bounce_sidecars(self):
        original = Path.cwd()
        with TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                root = Path('sessions/tracking_runs')
                root.mkdir(parents=True)
                identifier = 'a' * 32
                job = {'id': identifier, 'video_id': 'upload:d1.mp4',
                       'status': 'finished', 'start_frame': 10, 'end_frame': 20}
                (root / f'{identifier}.json').write_text(json.dumps(job), encoding='utf-8')
                (root / f'ball_track_{identifier}.bounces.json').write_text('[]', encoding='utf-8')
                found = latest_ball_tracking('upload:d1.mp4')
                self.assertEqual(found['id'], identifier)
                self.assertNotIn('start_frame', found)
            finally:
                os.chdir(original)


if __name__ == '__main__':
    unittest.main()
