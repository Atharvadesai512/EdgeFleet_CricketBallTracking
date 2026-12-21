"""Create a standalone, inspectable Windows trainer from the Round 8 recipe."""
from pathlib import Path
from textwrap import dedent, indent
from zipfile import ZipFile, ZIP_STORED

HERE = Path(__file__).resolve().parent
EXPORT = HERE.parent/'datasets/ball_annotations/exports'


def render():
    cells = dict(block.split('\n',1) for block in
                 (HERE/'round8_cells.py').read_text(encoding='utf-8').split('# %% ')[1:])
    def section(name,start,end=None):
        code=cells[name]
        a=code.index(start)
        return code[a:code.index(end,a) if end else None].rstrip()

    helpers = [
        section('setup','EXPECTED =','\n# Leave off'),
        section('setup','def sha(','def discover('),
        section('stage2','def pack():','\nresult = pack()').replace("'DOWNLOAD'", "'RESULT ZIP'").replace(
            'RUN.name[3:]', 'sha(candidate)[:8]'),
    ]
    parts = {
        'verify':section('setup','files = json.loads(').replace(", 'Public:', PUBLIC",""),
        'public':section('public','def audit_public('),
        'turf':section('turf','import importlib.util').replace('display(Image.fromarray(grid[:,:,::-1]))',
            "assert (RUN/'preview.jpg').is_file()"),
        'train_call':dedent(section('train_config','    model.train(','\n    best =')).replace(
            'batch=4, device=0, workers=2','batch=args.batch, device=0, workers=0'),
        'lineage':section('stage2','lineage =','def pack():'),
        'comparison':section('comparison','sys.path.insert(', "print('COMPARISON COMPLETE")+
            "\nprint('COMPARISON COMPLETE. Copy the result ZIP back to your computer.')",
    }
    template=(HERE/'round8_windows.py').read_text(encoding='utf-8')
    code = template.replace('def check_gpu():', '\n\n'.join(helpers)+'\n\ndef check_gpu():')
    for key,part in parts.items():
        pad=' '* (8 if key=='train_call' else 4)
        token=pad+'# INSERT '+key
        assert code.count(token)==1
        code=code.replace(token,indent(part,pad))
    assert 'batch=args.batch, device=0, workers=0' in code and '# INSERT' not in code
    assert 'kaggle_secrets' not in code and '/kaggle/' not in code
    compile(code,'train.py','exec')
    return code


if __name__=='__main__':
    code=render()
    dest=EXPORT/'Round8_Windows.zip'
    with ZipFile(dest.with_suffix('.partial'),'w',compression=ZIP_STORED) as z:
        z.writestr('train.py',code)
        z.write(HERE.parent/'docs/round8_windows.md','START_HERE.txt')
        z.write(EXPORT/'round8_turf.zip','round8_turf.zip')
    dest.with_suffix('.partial').replace(dest)
    print(dest,dest.stat().st_size)
