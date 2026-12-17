"""Post-fit OOB failures: actual sklearn model/cache/RNG snapshots."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess,warnings,stat
import numpy as np
import sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn_tree_runtime import tree_runtime_provenance
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for seed,cache in itertools.product([0,42,2**32-1],[0,3]):
  yield dict(kind=0,storage=0,target_kind=0,phase=-1,cache=cache,selected=1,seed=seed)
 for kind,storage,target,phase,cache,selected,seed in itertools.product([0,1],range(3),range(3),range(5),[0,3],[1,2],[0,42,2**32-1]):
  yield dict(kind=kind,storage=storage,target_kind=target,phase=phase,cache=cache,selected=selected,seed=seed)

def data(c):
 n=19;p=3;g=np.random.RandomState(886);x=g.normal(size=(n,p));x[g.uniform(size=x.shape)<.25]=0;w=np.resize([1.,.5,2.,0.,1.5],n)
 base=np.column_stack([np.arange(n)%2,(np.arange(n)//3)%2]);bad=base.copy()
 if c['target_kind']==0:bad[:,0]=np.arange(n)%3
 if c['target_kind']==1:bad[:,1]=0
 if c['target_kind']==2:bad[:,0]=0
 return x,w,base,bad

def reference(c,x,w,base,bad):
 r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']&1:r.normal()
 if c['cache']&2:other.normal()
 m=[RandomForestClassifier,ExtraTreesClassifier][c['kind']](max_depth=4,bootstrap=True,random_state=r)
 design=[x,csr_matrix(x),csc_matrix(x)][c['storage']];counts=None;error=None
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  if c['phase']>0:
   m.set_params(n_estimators=3,oob_score=c['phase'] in [2,3]);m.fit(design,base,sample_weight=w)
   if m.oob_score:
    counts=np.zeros(len(x),int)
    for sample in m.estimators_samples_:counts+=np.bincount(sample,minlength=len(x))==0
  if c['phase']==-1:error='intentional snapshot probe'
  else:
   m.set_params(n_estimators=3 if c['phase'] in [3,4] else 5,warm_start=c['phase']>0,oob_score=True,random_state=r if c['selected']==1 else other)
   try:m.fit(design,bad,sample_weight=w)
   except ValueError as e:error=str(e)
 result={}
 def emit(key,a):result[key]=np.asarray(a,dtype=float).ravel()
 trees=getattr(m,'estimators_',[])
 emit('failed',[error is not None]);emit('meta',[getattr(m,'n_features_in_',0),getattr(m,'n_outputs_',1),len(trees)])
 emit('classes_width',np.atleast_1d(m.n_classes_) if hasattr(m,'n_classes_') else [])
 emit('seeds',[e.random_state for e in trees])
 for i,e in enumerate(trees,1):
  emit('tree'+str(i),[e.tree_.node_count,e.get_depth(),e.get_n_leaves(),e.n_outputs_]);emit('tree'+str(i)+'_classes',np.atleast_1d(e.n_classes_))
 has=hasattr(m,'oob_decision_function_')
 if has and error is None:
  counts=np.zeros(len(x),int)
  for sample in m.estimators_samples_:counts+=np.bincount(sample,minlength=len(x))==0
 emit('cache',[has]);emit('oob_score',[m.oob_score_] if has else []);emit('oob_counts',counts if has else [])
 if has:
  for k in range(2):emit('oob'+str(k+1),m.oob_decision_function_[:,:,k])
 for j in range(1,4):
  emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return result,error

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);ap.add_argument('--rng-decoder',required=True,type=Path);ap.add_argument('--limit',type=int);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();digest=sha(a.executable);decoder_digest=sha(a.rng_decoder);records=[];rng_expected=[];configs=list(fixtures())[:a.limit];rng_input=a.report.with_suffix('.rng.in');rng_output=a.report.with_suffix('.rng.out');rng_file=rng_input.open('w');rng_file.write(str(len(configs))+'\n');groups=rng_values=accepted=rejected=probes=0;maximum={};ih=hashlib.sha256();oh=hashlib.sha256()
 if a.smoke:
  configs=[c for c in configs if c['phase']==-1 or c['seed']==42 and c['cache']==3 and (c['target_kind']==0 and c['phase']==2 or c['target_kind'] in [1,2] and c['phase']==4)]
  rng_file.seek(0);rng_file.truncate();rng_file.write(str(len(configs))+'\n')
 for index,c in enumerate(configs):
  x,w,base,bad=data(c);header=[len(x),x.shape[1],c['kind'],c['storage'],c['target_kind'],c['phase'],c['cache'],c['selected'],c['seed']]
  text=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.column_stack([x,w,base,bad]));ih.update(text.encode())
  inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  if out.exists():
   assert out.resolve().parent==a.report.resolve().parent and not out.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;out.unlink()
  run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True)
  assert out.is_file(),(index,c,run.returncode,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes());expected,error=reference(c,x,w,base,bad);diff=[]
  for key in ['rng_bytes','other_bytes']:
   raw=actual.pop(key).astype(np.int8);rng_file.write(str(len(raw))+'\n'+' '.join(map(str,raw.tolist()))+'\n')
  rng_expected.append({k:expected.pop(k) for k in list(expected) if k.startswith(('tail','other'))})
  accepted+=error is None;rejected+=error is not None;probes+=c['phase']==-1
  if run.returncode!=(1 if error else 0):diff.append('exit_code')
  if error and 'fscikit-learn:' not in run.stdout:diff.append('guard_diagnostic')
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=expected[key];groups+=1;rng=key.startswith(('tail','other'));exact=rng or key in ['failed','meta','classes_width','seeds','cache','oob_counts'] or key.startswith('tree')
   if rng:rng_values+=got.size
   if got.shape!=want.shape or not np.allclose(got,want,rtol=0 if exact else 3e-10,atol=0 if exact else 3e-12,equal_nan=True):diff.append(key)
   if got.shape==want.shape:
    finite=np.isfinite(got)&np.isfinite(want);maximum[key]=max(maximum.get(key,0),float(np.max(abs(got[finite]-want[finite]),initial=0)))
  record=dict(index=index,config=c,source_error=error,returncode=run.returncode,differences=sorted(diff))
  if diff:record.update(stdout=run.stdout,stderr=run.stderr,failed_fields={k:dict(source=expected[k].tolist(),native=actual[k].tolist()) for k in diff if k in actual and k in expected})
  records.append(record)
  if index%120==0:print(index+1,'OOB guard snapshots checked',flush=True)
 rng_file.close()
 decoded=subprocess.run([str(a.rng_decoder),str(rng_input),str(rng_output)],capture_output=True,text=True);assert decoded.returncode==0,(decoded.stdout,decoded.stderr)
 decoded_values={key:np.asarray(values,dtype=float) for key,*values in map(str.split,rng_output.read_text().splitlines())}
 for index,expected in enumerate(rng_expected):
  for key,want in expected.items():
   name=f'{index}_'+key;got=decoded_values.pop(name);groups+=1;rng_values+=got.size
   if not np.array_equal(got,want):
    records[index]['differences'].append(key);records[index].setdefault('failed_fields',{})[key]=dict(source=want.tolist(),native=got.tolist())
   maximum[key]=max(maximum.get(key,0),float(np.max(abs(got-want),initial=0)))
 assert not decoded_values and sha(a.rng_decoder)==decoder_digest and sha(a.executable)==digest
 root=Path(sklearn.__file__).parent;paths=[root/p for p in ['ensemble/_forest.py','ensemble/_base.py','tree/_classes.py']]
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',configurations=len(records),accepted=accepted,rejected=rejected,hook_probes=probes,groups=groups,rng_values=rng_values,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maximum,sklearn=sklearn.__version__,numpy=np.__version__,runtime=tree_runtime_provenance(),native_sha256=digest,decoder_sha256=decoder_digest,raw_rng_input_sha256=sha(rng_input),decoded_rng_output_sha256=sha(rng_output),validator_sha256=sha(__file__),source_sha256={str(p):sha(p) for p in paths},input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'guard snapshots',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
