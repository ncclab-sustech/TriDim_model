"""Full benchmark with an isolated working directory for each dataset and seed."""
import argparse,concurrent.futures,datetime,json,os,queue,subprocess,sys
from pathlib import Path
import yaml
ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=json.loads((ROOT/'reported/protocol.json').read_text())

def benchmark_split(root, dataset, seed):
    """Build SEED-V participant or SleepEDF recording splits in local row order."""
    from collections import defaultdict
    import numpy as np
    import zarr

    stores = list(Path(root).glob("*.zarr"))
    if len(stores) != 1:
        raise ValueError(f"Expected one Zarr store under {root}")
    store = stores[0]
    group = zarr.open_group(str(store), mode="r")
    labels = group["labels"][:].reshape(-1)
    valid = group["valid_time_samples"][:] > 0 if "valid_time_samples" in group else labels >= 0
    sleep = dataset == "SleepEDF_full"
    ids = group["subject_ids"][:].astype(str) if "subject_ids" in group else None
    if ids is None or (sleep and len(np.unique(ids[valid])) != 153):
        import pandas as pd
        index = pd.read_parquet(store.parent / "sample_index.parquet")
        column = "session_id" if sleep and index["subject_id"].nunique() != 153 else "subject_id"
        ids = index[column].astype(str).to_numpy()
    units = np.unique(ids[valid])
    if len(units) != (153 if sleep else 16):
        raise ValueError(f"Unexpected number of split units for {dataset}: {len(units)}")
    np.random.default_rng(seed).shuffle(units)
    n_train, n_val = round(0.8 * len(units)), round(0.1 * len(units))
    parts = np.split(units, [n_train, n_train + n_val])
    splits = {name: np.flatnonzero(valid & np.isin(ids, part)).tolist()
              for name, part in zip(("train", "val", "test"), parts)}
    if sleep:
        # Keep at most 40 training epochs per recording and sleep stage.
        groups = defaultdict(list)
        for i in splits["train"]:
            groups[ids[i], labels[i]].append(i)
        rng = np.random.default_rng(seed)
        selected = []
        for key in sorted(groups):
            rows = np.asarray(groups[key])
            rng.shuffle(rows)
            selected.extend(rows[:40].tolist())
        splits["train"] = sorted(selected)
    return {"dataset": dataset, "seed": seed, "splits": splits}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--datasets',nargs='+',choices=list(PROTOCOL['configs']),default=list(PROTOCOL['configs']))
    p.add_argument('--gpus',nargs='+',default=['0'])
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--five-seeds',action='store_true',help='Run seeds 17, 42, 43, 44 and 45')
    a=p.parse_args()
    if len(a.gpus)!=len(set(a.gpus)):p.error('GPU identifiers must be unique')
    if len(a.datasets)!=len(set(a.datasets)):p.error('Datasets must be unique')
    data=os.environ.get('TRIDIM_DATA_ROOT')
    if not data and not a.dry_run:p.error('Set TRIDIM_DATA_ROOT to the prepared dataset parent directory')
    output=(a.output_dir or ROOT/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S')).resolve()
    if not a.dry_run:output.mkdir(parents=True,exist_ok=False)
    jobs=[]
    for ds in a.datasets:
        original=ROOT/PROTOCOL['configs'][ds]
        for seed in ([17,42,43,44,45] if a.five_seeds else PROTOCOL['seeds']):
            cfg=yaml.safe_load(original.read_text());params=cfg['params']
            assert params['model']==PROTOCOL['model'] and params['seeds']==[5,42,43]
            assert params['train_ratio']==.8 and params['val_ratio']==.1 and params['select_metric']=='Accuracy'
            target=output/f'{ds}_seed{seed}'
            cfg['root_path']=str(Path(cfg['root_path'].replace('${TRIDIM_DATA_ROOT}',data or '/path/to/preprocessed/eeg')).resolve())
            params.update(seeds=[seed],seed=seed,seed_start=seed,itr=1,gpu=0,gpu_idx=[0],use_multi_gpu=False)
            if a.five_seeds:
                params['renormalize_axis_fusion']=True
            for mapping in [cfg,params]:
                for key in ['electrode_csv','canonical_channel_coord_path','input_channel_coord_path','external_split_manifest']:
                    if isinstance(mapping.get(key),str):
                        if key=='external_split_manifest' and a.five_seeds:
                            mapping[key]=str(target/'split.json')
                            continue
                        mapping[key]=str((ROOT/mapping[key].format(seed=seed)).resolve())
                        assert Path(mapping[key]).is_file(),mapping[key]
            command=[sys.executable,str(ROOT/'run.py'),'--model',PROTOCOL['model'],'--data',ds,'--dataset_paths_yaml',str(target/'config.yaml'),'--root_path',cfg['root_path'],'--seeds',str(seed),'--seed_start',str(seed),'--gpu','0','--gpu_idx','0']
            if a.dry_run:
                print(json.dumps({'dataset':ds,'seed':seed,'cwd':str(target),'config':str(original),'command':command}));continue
            assert Path(cfg['root_path']).is_dir(),cfg['root_path']
            target.mkdir()
            if a.five_seeds and params.get('external_split_manifest'):
                manifest=benchmark_split(cfg['root_path'],ds,seed)
                (target/'split.json').write_text(json.dumps(manifest))
            (target/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
            jobs.append((target,command))
    if a.dry_run:return 0
    pending=queue.Queue()
    for j in jobs:pending.put(j)
    def worker(gpu):
        failures=0
        while True:
            try:target,command=pending.get_nowait()
            except queue.Empty:return failures
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT)+os.pathsep+env.get('PYTHONPATH',''))
            (target/'command.json').write_text(json.dumps({'command':command,'cwd':str(target),'gpu':gpu},indent=2))
            with (target/'train.log').open('x') as log:
                result=subprocess.run(command,cwd=target,env=env,stdout=log,stderr=subprocess.STDOUT)
            (target/'exit_code.txt').write_text(str(result.returncode));failures+=int(result.returncode!=0)
            print(target.name,'exit',result.returncode,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        failed=sum(pool.map(worker,a.gpus))
    print(f'Finished {len(jobs)} runs; {failed} failed. Outputs: {output}')
    return int(failed>0)

if __name__=='__main__':raise SystemExit(main())
