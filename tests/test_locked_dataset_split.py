import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from types import SimpleNamespace

from umpire.annotation_store import AnnotationStore,source_key,split_records
from umpire.dataset_split import validate_plan
from backend.annotation_api import make_annotation_router
from data_prep.train_ball_yolo26 import checkpoint_sources


def entry(role,group): return {'role':role,'group':group,'name':group+'.mp4'}


class LockedSplitTests(unittest.TestCase):
    def test_holdout_does_not_disable_automatic_roles_for_other_matches(self):
        from data_prep.feedback_dataset import roles
        groups = dict(a="match", b="match", c="other", d="third")
        plan = dict(version=1, mode="holdout_only", sources={"a":entry("test", "locked")})
        rows = [dict(source_key=k, group=v, kind="ball") for k, v in groups.items()]
        train, val, info = split_records(rows, plan)
        self.assertEqual({r["source_key"] for r in train+val}, {"c", "d"})
        self.assertEqual(info["test"], 2)
        split = roles(groups, groups, plan, {})
        self.assertEqual([split[key]["role"] for key in "ab"], ["test", "test"])
        self.assertIn(split["c"]["role"], {"train", "val"})
        with self.assertRaises(ValueError):
            validate_plan(dict(plan, sources={"a":entry("train", "locked")}))

    def test_new_night_examples_cannot_be_automatically_reassigned_to_validation(self):
        rows=[{'id':str(i),'source_key':'night','group':'user-edited','kind':'ball'} for i in range(73)]
        rows += [{'id':'old','source_key':'day','group':'old','kind':'ball'}]
        plan={'version':1,'sources':{'night':entry('train','night-session'),
                                   'day':entry('train','day-session'),'new':entry('val','new-session')}}
        train,val,info=split_records(rows,plan)
        self.assertEqual(len(train),74);self.assertEqual(val,[])
        self.assertFalse(info['ready'])
        self.assertEqual({r['group'] for r in train},{'night-session','day-session'})
        self.assertTrue(all(r['group']=='user-edited' for r in rows[:73]))

    def test_same_session_clips_cannot_have_conflicting_roles(self):
        plan={'version':1,'sources':{'a':entry('train','one-match'),'b':entry('val','one-match')}}
        with self.assertRaisesRegex(ValueError,'different split roles'): validate_plan(plan)

    def test_unknown_recordings_stay_out_of_training(self):
        rows=[{'id':'unassigned','source_key':'unknown','kind':'ball'}]
        train,val,info=split_records(rows,{'version':1,'sources':{'known':entry('train','match')}})
        self.assertEqual(train,[]);self.assertEqual(val,[])
        self.assertEqual(info['unassigned'],1)

    def test_reserved_test_pixels_never_enter_a_training_snapshot(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);store=AnnotationStore(root/'labels');image=np.zeros((32,48,3),np.uint8)
            sources={}
            for name,role in (('train','train'),('val','val'),('test','test')):
                path=root/(name+'.mp4');path.write_bytes(name.encode())
                sources[source_key(path)]=entry(role,name+'-session')
                store.save(path,path.name,1,30,'ball',[10,10,15,15],image)
            (store.root/'split_plan.json').write_text(json.dumps({'version':1,'sources':sources}))
            original=(store.root/'annotations.jsonl').read_bytes()
            result=store.snapshot();snapshot=store.root/'snapshots'/result['id']
            rows=list(map(json.loads,(snapshot/'annotations.jsonl').read_text().splitlines()))
            self.assertEqual(result['total'],2);self.assertEqual(result['saved_total'],3)
            self.assertEqual(result['test'],1)
            self.assertEqual({r['split'] for r in rows},{'train','val'})
            reserved=json.loads((snapshot/'reserved_labels.json').read_text())
            self.assertEqual(len(reserved),1)
            all_files=[p.name for p in snapshot.rglob('*') if p.is_file()]
            self.assertNotIn(reserved[0]['id']+'.jpg',all_files)
            self.assertEqual((store.root/'annotations.jsonl').read_bytes(),original)

    def test_inherited_session_cannot_be_validation_under_a_different_source_hash(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'seed.training.json').write_text(json.dumps({'training_source_keys':['old-day']}))
            rows=[{'source_key':'old-day','group':'same-match','split':'train'},
                  {'source_key':'new-trim','group':'same-match','split':'val'}]
            (root/'annotations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            with self.assertRaisesRegex(ValueError,'recording group already used'):
                checkpoint_sources(root,str(root/'seed.pt'))

    def test_api_displays_locked_role_and_blocks_gpu_export_until_validation_exists(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);video=root/'flight.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            for _ in range(5): writer.write(np.zeros((48,64,3),np.uint8))
            writer.release()
            router,store,_,_=make_annotation_router(SimpleNamespace(video_dirs=str(root)),root/'labels')
            store.save(video,video.as_posix(),1,10,'ball',[10,10,16,16],np.zeros((48,64,3),np.uint8))
            plan={'version':1,'sources':{source_key(video):entry('train','night'),'future':entry('val','new-camera')}}
            (store.root/'split_plan.json').write_text(json.dumps(plan))
            app=FastAPI();app.include_router(router)
            @app.exception_handler(ValueError)
            async def invalid(request,exc): return JSONResponse({'detail':str(exc)},status_code=400)
            with TestClient(app) as client:
                state=client.get('/api/umpire/annotation/state',params={'video_id':video.as_posix()}).json()
                self.assertEqual(state['recording_split']['role'],'train')
                self.assertTrue(state['recording_split']['locked'])
                self.assertEqual(state['dataset']['train'],1)
                blocked=client.post('/api/umpire/annotation/prepare')
                self.assertEqual(blocked.status_code,400)
                self.assertIn('validation footage',blocked.json()['detail'])


if __name__=='__main__': unittest.main()
