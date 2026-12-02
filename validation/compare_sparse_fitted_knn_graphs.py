from pathlib import Path
import argparse,os,sys,hashlib,json,subprocess,warnings,itertools
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np, sklearn
from sklearn.neighbors import NearestNeighbors,KNeighborsClassifier,KNeighborsRegressor,kneighbors_graph
from compare_sparse_neighbors import sparse
parser=argparse.ArgumentParser(description='Strict stored-order cosine graphs for CSR-fitted NN/KNN estimators')
parser.add_argument('--executable',type=Path,required=True);parser.add_argument('--report',type=Path,required=True)
parser.add_argument('--seed',type=int,action='append');args=parser.parse_args()
work=args.report.resolve().parent;work.mkdir(parents=True,exist_ok=True);fixtures=[];expected=[];text=[]
with warnings.catch_warnings():
 warnings.simplefilter('ignore')
 for seed in args.seed or [0,7,42,2026,314159]:
  rng=np.random.default_rng(seed);x=rng.normal(size=(13,3));x[rng.random(x.shape)<.4]=0;x[4]=x[0];x[-1]=0
  for storage,k,same in itertools.product([1,2,3],[1,3,12,13],[False,True]):
   if not same and k==13:continue
   train=sparse(x,storage)
   cfg=dict(seed=seed,storage=storage,k=k,include_self=same)
   text.extend([' '.join(map(str,[*train.shape,train.nnz,k,int(same)])), ' '.join(map(str,train.indptr+1)), ' '.join(map(str,train.indices+1)), ' '.join(format(float(v),'.17g') for v in train.data)])
   for family in [0,1,2]:
    cls=[NearestNeighbors,KNeighborsClassifier,KNeighborsRegressor][family]
    model=cls(metric='cosine',algorithm='brute')
    model.fit(train) if family==0 else model.fit(train,np.arange(len(x))%2 if family==1 else np.arange(len(x)))
    expected.append(kneighbors_graph(model,k,mode='distance',metric='cosine',include_self=same));fixtures.append(dict(cfg,family=family))
input_text='\n'.join(text)+'\n';(work/'input.txt').write_text(input_text)
exe=args.executable.resolve();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();digest=sha(exe)
run=subprocess.run([str(exe.resolve())],input=input_text,capture_output=True,text=True)
(work/'output.txt').write_text(run.stdout);(work/'stderr.txt').write_text(run.stderr)
assert run.returncode==0,(run.returncode,run.stderr)
lines=iter(run.stdout.splitlines());differences=[];passed=0
for cfg,want in zip(fixtures,expected):
 actual=[np.fromstring(next(lines),sep=' ',dtype=dtype) for dtype in [int,int,float]]
 for field,a,b in zip(['indptr','indices','data'],actual,[want.indptr+1,want.indices+1,want.data]):
  equal=np.array_equal(a,b) if field!='data' else np.allclose(a,b,rtol=3e-8,atol=3e-8)
  if not equal:differences.append(dict(cfg,field=field,actual=a.tolist(),expected=b.tolist()))
  else:passed+=1
assert not list(lines);assert sha(exe)==digest
report=dict(verification_complete=not differences,fixtures=len(fixtures),passed_groups=passed,differences=differences,sklearn=sklearn.__version__,executable_sha256=digest,validator_sha256=sha(__file__),input_sha256=sha(work/'input.txt'))
args.report.write_text(json.dumps(report,indent=2)+'\n')
print(len(fixtures),'fitted CSR KNN graphs;',passed,'groups passed;',len(differences),'differences')
assert not differences,[(item['seed'],item['storage'],item['k'],item['include_self'],item['family'],item['field']) for item in differences]
print('Strict fitted CSR cosine graph parity PASS')
