"""Student-operated orchestration. Scientific work remains in src.tabular."""
import argparse, os, sys, time, shutil, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ['OPENBLAS_CORETYPE']='Cooperlake'
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
from src import tabular as t

def archive():
    target=t.config.PROCESSED_DIR/'evidence_archive'/('student_reproduction_'+str(time.time_ns()))
    target.mkdir(parents=True)
    shutil.copytree(ROOT/'results',target/'results')
    shutil.copyfile(ROOT/'book/02_preprocessing_tabular.ipynb',target/'notebook.ipynb')
    files={str(p.relative_to(ROOT)):t.sha256_file(p) for p in (ROOT/'results').glob('*.csv')}
    # Verify both writer locks before moving either directory.
    from contextlib import ExitStack
    bases=[t.config.PROCESSED_DIR/'full/phase4'/n for n in ('encoding','selection')]
    with ExitStack() as stack:
        for base in bases: stack.enter_context(t.selection_writer(base))
    for base in bases:
        resolved=base.resolve()
        t.require(resolved.parent==(t.config.PROCESSED_DIR/'full/phase4').resolve(),'Archive containment')
        shutil.move(str(base),str(target/base.name))
    t.write_json(target/'official_hashes.json',files)
    print('Original evidence retained at',target,flush=True)

def notebook_copy(clean,smoke,resume=None):
    if resume:
        target=Path(resume).resolve()
        t.require(target.is_relative_to((t.config.PROCESSED_DIR/'isolated_reproduction').resolve()),'Isolated copy containment')
        shutil.copyfile(ROOT/'book/02_preprocessing_tabular.ipynb',target/'book/02_preprocessing_tabular.ipynb')
    else:
        target=t.config.PROCESSED_DIR/'isolated_reproduction'/str(time.time_ns())
        target.mkdir(parents=True)
        for name in ('src','results','book'):
            shutil.copytree(ROOT/name,target/name,ignore=shutil.ignore_patterns('__pycache__','_build'))
        (target/'data/processed').mkdir(parents=True)
        shutil.copytree(ROOT/'data/raw',target/'data/raw',ignore=shutil.ignore_patterns('.cache'))
        for path in t.config.PROCESSED_DIR.iterdir():
            if path.is_file(): shutil.copyfile(path,target/'data/processed'/path.name)
        for mode in ('full','fast'):
            source=t.config.PROCESSED_DIR/mode
            if source.exists():
                # Do not recursively copy archives/review workspaces.
                def ignore(directory,names):
                    return [n for n in names if n in ('review_fixes','review_corrections','selection_closeout','source_recovery','.cache','full_verification','verification','r','preview','_build') or
                            (clean and Path(directory).name=='phase4' and n in ('encoding','selection'))]
                shutil.copytree(source,target/'data/processed'/mode,ignore=ignore)
    import nbformat
    from nbclient import NotebookClient
    os.environ['PHASE4_FAST']='1' if smoke else '0'
    os.environ['IPYTHONDIR']=str(target/'ipython')
    os.environ['JUPYTER_RUNTIME_DIR']=str(target/'jupyter_runtime')
    path=target/'book/02_preprocessing_tabular.ipynb'
    nb=nbformat.read(path,as_version=4)
    NotebookClient(nb,timeout=1800,kernel_name='python3',resources={'metadata':{'path':str(target)}}).execute()
    counts=[c.execution_count for c in nb.cells if c.cell_type=='code']
    t.require(counts==list(range(1,len(counts)+1)),'Genuine fresh-kernel sequential execution')
    nbformat.write(nb,path)
    t.write_json(target/'execution.json',{'status':'PASS','FAST':smoke,'counts':counts,'notebook':str(path)})
    if not smoke:
        # Publish the genuinely executed notebook only after both full section
        # verifiers have run in its cells and scientific checks have passed.
        for name in t.config.PHASE4_SCIENTIFIC_RESULTS:
            regenerated=target/'data/processed/full/phase4'/t.config.PHASE4_GENERATED_RESULTS/name
            if regenerated.exists():
                t.require(t.encoding_scientific_digest(t.encoding_read_csv(regenerated)) ==
                          t.encoding_scientific_digest(t.encoding_read_csv(ROOT/'results'/name)),
                          'Isolated Phase 4A science differs: '+name)
        shutil.copyfile(path, ROOT/'book/02_preprocessing_tabular.ipynb')
    print('Executed isolated notebook:',path,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('archive','run','verify','notebook-copy','clean-copy'))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume-copy')
    args=parser.parse_args()
    if args.action=='archive': archive()
    elif args.action=='run': t.ensure_encoding(args.smoke);t.ensure_selection(args.smoke)
    elif args.action=='verify': t.verify_encoding_results(args.smoke);t.verify_selection(args.smoke)
    else: notebook_copy(args.action=='clean-copy',args.smoke,args.resume_copy)
