"""Explicit recording roles for training, validation and reserved final tests."""
from __future__ import annotations

import json
from pathlib import Path


def load_plan(root:Path):
    path=root/'split_plan.json'
    if not path.is_file(): return None
    plan=json.loads(path.read_text(encoding='utf-8'))
    validate_plan(plan)
    return plan


def validate_plan(plan):
    if plan.get('version')!=1 or not isinstance(plan.get('sources'),dict):
        raise ValueError('Invalid recording split plan')
    groups={}
    for key,entry in plan['sources'].items():
        if not isinstance(entry,dict): raise ValueError('Invalid recording entry in split plan')
        role=entry.get('role');group=entry.get('group')
        if plan.get("mode") == "holdout_only" and role != "test":
            raise ValueError("Evaluation-only reservations must use the test role")
        if not key or role not in {'train','val','test'} or not isinstance(group,str) or not group.strip():
            raise ValueError('Each planned source needs a train/val/test role and recording group')
        if group in groups and groups[group]!=role:
            raise ValueError('Clips from one recording group cannot have different split roles')
        groups[group]=role


def source_role(plan,key):
    if plan is None: return None
    entry=plan['sources'].get(key)
    if not entry and plan.get("mode") == "holdout_only":
        return None
    return ({**entry,'locked':True} if entry else
            {'role':'unassigned','group':'','locked':False})


def held_out_groups(plan, groups):
    """Protect both the planned group and any annotation aliases for a reserved source."""
    if not plan or plan.get("mode") != "holdout_only":
        return set()
    validate_plan(plan)
    return ({entry["group"] for entry in plan["sources"].values()}
            | set(plan["sources"]) | {groups[key] for key in plan["sources"] if groups.get(key)})


def split_planned(rows,plan):
    validate_plan(plan)
    partitions={'train':[],'val':[],'test':[],'unassigned':[]}
    for row in rows:
        entry=plan['sources'].get(row.get('source_key'))
        if entry is None:
            partitions['unassigned'].append(row)
        else:
            partitions[entry['role']].append({**row,'group':entry['group'],'split_role':entry['role']})
    train,val=partitions['train'],partitions['val']
    ready=any(r['kind']=='ball' for r in train) and any(r['kind']=='ball' for r in val)
    message=f"Locked split: {len(train)} training frames; {len(val)} validation frames. "
    if not ready:
        names=sorted({e.get('name',e['group']) for e in plan['sources'].values() if e['role']=='val'})
        message+='Training waits for visible-ball labels in validation footage: '+', '.join(names)+'. '
    else:
        message+='Training and validation recordings are fixed by the saved plan. '
    message+='Final-test and unassigned recordings stay out of the training download.'
    info={'mode':'locked_source_groups','plan_name':plan.get('name','Recording roles'),
          'ready':ready,'train':len(train),'val':len(val),'test':len(partitions['test']),
          'unassigned':len(partitions['unassigned']),
          'positives':sum(r['kind']=='ball' for r in rows),'negatives':sum(r['kind']=='no_ball' for r in rows),
          'train_positives':sum(r['kind']=='ball' for r in train),'val_positives':sum(r['kind']=='ball' for r in val),
          'total':len(rows),'groups':len({r['group'] for items in partitions.values() for r in items if r.get('group')}),
          'validation_groups':sorted({e['group'] for e in plan['sources'].values() if e['role']=='val'}),
          'planned_test_sources':sum(e['role']=='test' for e in plan['sources'].values()),
          'message':message}
    return train,val,info
