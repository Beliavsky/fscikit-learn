"""Bandwidth subsampling streams and numerical branches versus actual sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess
import numpy as np
import sklearn,scipy
from sklearn.cluster import estimate_bandwidth
import sklearn.cluster._mean_shift as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for index,((n,p),seed,pattern) in enumerate(itertools.product([(1,1),(19,3),(499,1),(500,3),(501,3),(1001,17)],[0,42,2**32-1],['normal','duplicates','translated','large'])):
  x=np.random.RandomState(600+n+p).normal(size=(n,p))
  if pattern=='duplicates':x[1::2]=x[0]
  if pattern=='translated':x+=1e6
  if pattern=='large':x*=1e150
  selected=[[1,1,1,1,1,1],[1,2,0,1,2,1],[0,1,2,2,0,1]][index%3]
  yield dict(n=n,p=p,seed=seed,pattern=pattern,cache=(index//2)%2,selected=selected),x

def steps(c):return list(zip([0,17,c['n'],c['n']+11,1,0],[0.,.3,.5,1.,1.,.3],c['selected']))

def reference(c,x):
 r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:r.normal()
 result={}
 for step,(ns,q,selected) in enumerate(steps(c),1):
  value=estimate_bandwidth(x,quantile=q,n_samples=ns or None,random_state=[7,r,other][selected])
  def emit(key,a):result[f'{step}_'+key]=np.asarray(a,dtype=float).ravel()
  emit('bandwidth',[value])
  for j in range(1,4):
   emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 frozen={str(p):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__)]};records=[];groups=rng_values=0;maximum=scaled=0.;exact_bandwidth=0;ih=hashlib.sha256();oh=hashlib.sha256()
 for index,(c,x) in enumerate(fixtures()):
  text=f"{c['n']} {c['p']} 6 {c['seed']} {c['cache']}\n"+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in x)+''.join(f'{ns} {selected} {q}\n' for ns,q,selected in steps(c))
  ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);assert run.returncode==0,(index,c,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes());expected=reference(c,x);diff=[]
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=expected[key];field=key.split('_',1)[1];groups+=1
   if field!='bandwidth':rng_values+=got.size
   if got.shape!=want.shape or not np.allclose(got,want,rtol=3e-12 if field=='bandwidth' else 0,atol=3e-12 if field=='bandwidth' else 0,equal_nan=True):diff.append(key)
   if field=='bandwidth' and got.shape==want.shape:
    if got[0]==want[0]==0 and np.signbit(got[0])!=np.signbit(want[0]):diff.append(key+'_zero_sign')
    exact_bandwidth+=int(np.array_equal(got,want,equal_nan=True));maximum=max(maximum,float(abs(got[0]-want[0])));scaled=max(scaled,float(abs(got[0]-want[0])/(1+abs(want[0]))))
  record=dict(index=index,config=c,differences=sorted(diff))
  if diff:record['failed_fields']={k:dict(source=expected[k].tolist(),native=actual[k].tolist()) for k in diff if k in actual and k in expected}
  records.append(record)
  if index%6==0:print(index+1,'bandwidth stream workflows checked',flush=True)
 assert all(sha(p)==h for p,h in frozen.items())
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),queries=6*len(records),groups=groups,rng_values=rng_values,exact_bandwidth_groups=exact_bandwidth,max_absolute_bandwidth_error=maximum,max_scaled_bandwidth_error=scaled,records=records,failures=[r['index'] for r in records if r['differences']],sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,inputs=frozen,input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
