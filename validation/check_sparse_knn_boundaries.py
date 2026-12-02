"""Check CSR KNN neighbor-count boundaries against scikit-learn."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'fpm.toml').is_file())
sys.path.insert(0,str(ROOT/'validation'))
import compare_sparse_knn as oracle
BASE_FIXTURES=oracle.fixtures


def fixtures(seed):
    layouts={(1,2,0),(2,3,1),(1,0,2),(0,2,0)}
    for x,q,y,truth,sw,cfg in BASE_FIXTURES(seed):
        if cfg['mutate'] or cfg['metric'] not in {0,1,3}:
            continue
        if (cfg['training'],cfg['query'],cfg['kind']) not in layouts:
            continue
        for k in [1,len(x)-1,len(x)]:
            yield x,q,y,truth,sw,dict(cfg,k=k)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--executable',required=True,type=Path)
    parser.add_argument('--results-dir',required=True,type=Path)
    parser.add_argument('--seed',action='append',type=int)
    args=parser.parse_args()
    args.executable=args.executable.resolve()
    args.results_dir=args.results_dir.resolve()
    seeds=args.seed or [0]
    assert all(sum(1 for _ in fixtures(seed))==144 for seed in seeds)
    original_args=sys.argv
    sys.argv=[__file__,'--executable',str(args.executable),'--results-dir',str(args.results_dir)]
    for seed in seeds:
        sys.argv+=['--seed',str(seed)]
    oracle.fixtures=fixtures
    try:
        oracle.main()
    finally:
        oracle.fixtures=BASE_FIXTURES
        sys.argv=original_args
    path=args.results_dir/'sparse_knn.json'
    report=json.loads(path.read_text())
    assert report['verification_complete'] and report['fixtures']==144*len(seeds)
    report.update(boundary_recipe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  neighbor_counts=['1','n-1','n'])
    path.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
