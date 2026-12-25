"""Recompute both Full benchmarks from the archived results and logs."""
import json,statistics,hashlib,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
protocol=json.loads((root/'reported/protocol.json').read_text())
records=json.loads((root/'reported/full_24_runs.json').read_text())
expected={(d,s) for d in protocol['configs'] for s in [5,42,43]}
assert len(records)==24 and {(r['dataset'],r['seed']) for r in records}==expected
for r in records:
    assert r['model']==protocol['model'] and 0<=r['test_accuracy']<=1
    log=(root/r['log_file']).read_bytes()
    assert hashlib.sha256(log).hexdigest()==r['log_sha256'],r['log_file']
    values=re.findall(r'Test results ---.*?Accuracy: ([0-9.]+)',log.decode('utf-8'))
    assert values and abs(float(values[-1])-r['test_accuracy'])<1e-5,r['log_file']
print("Three-seed archive")
means=[]
for ds in protocol['configs']:
    values=[r['test_accuracy']*100 for r in records if r['dataset']==ds]
    mean=statistics.mean(values);means.append(mean)
    print(f'{ds}: {mean:.2f} +/- {statistics.stdev(values):.2f}%')
macro=statistics.mean(means)
assert abs(macro-protocol['macro_accuracy_percent'])<1e-10
assert round(macro,2)==57.70
print(f'Full, eight-dataset macro average: {macro:.10f}% -> {macro:.2f}%')
print("Five-seed benchmark")
means = []
for ds in protocol['configs']:
    values = []
    for seed in (17, 42, 43, 44, 45):
        path = root / 'logs/full_5seeds' / f'{ds}_seed{seed}.log'
        log = path.read_text(encoding='utf-8')
        assert f'tridim_{ds}_' in log and f'_seed_{seed}_' in log, path
        scores = re.findall(r'^Test results ---.*?Accuracy: ([0-9.]+)', log, re.M)
        assert len(scores) == 1 and 0 <= float(scores[0]) <= 1, path
        values.append(100 * float(scores[0]))
    means.append(statistics.mean(values))
    print(f'{ds}: {means[-1]:.2f} +/- {statistics.stdev(values):.2f}%')
macro = statistics.mean(means)
assert round(macro, 2) == 57.28
print(f'Full, eight-dataset macro average: {macro:.2f}%')
hashes=root/'release_sha256.json'
if hashes.exists():
    for rel,digest in json.loads(hashes.read_text()).items():
        assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest,rel
    print('Release file hashes verified.')
