"""Borrowed bicluster/checkerboard streams against actual sklearn generators."""
from pathlib import Path
import argparse,hashlib,itertools,json,subprocess
import numpy as np
import sklearn
from sklearn.datasets import make_biclusters,make_checkerboard
import sklearn.datasets._samples_generator as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixtures():
 for index,((n,p),seed,(kr,kc),scenario,shuffle) in enumerate(itertools.product([(0,0),(0,7),(7,0),(1,1),(7,3),(61,62),(1000,3)],[0,42,2**32-1],[(1,1),(2,2),(3,4),(7,2)],range(3),[0,1])):
  noise,low,high=[(0.,10.,100.),(.25,-3.,7.),(1e308,2.,2.)][scenario]
  selected=[[1,1,1,1,1,1],[1,2,0,1,2,1],[0,1,2,2,0,1]][index%3]
  yield dict(n=n,p=p,seed=seed,kr=kr,kc=kc,noise=noise,low=low,high=high,shuffle=shuffle,cache=(index//2)%2,selected=selected)

def reference(c):
 r=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:r.normal()
 result={}
 for step in range(1,7):
  kind=(step-1)%3;clusters=(c['kr'],c['kc']) if kind==2 else c['kr']
  with np.errstate(over='ignore',invalid='ignore'):
   x,rows,cols=(make_biclusters if kind==0 else make_checkerboard)(shape=(c['n'],c['p']),n_clusters=clusters,noise=c['noise'],minval=c['low'],maxval=c['high'],shuffle=bool(c['shuffle']),random_state=[7,r,other][c['selected'][step-1]])
  def emit(key,a):result[f'{step}_'+key]=np.asarray(a,dtype=float).ravel()
  emit('data',x);emit('rows',rows);emit('cols',cols);emit('metadata',[c['n'],c['p'],len(rows)])
  for j in range(1,4):
   emit('tail'+str(j),[r.normal(),r.uniform(),float(r.randint(0,2**32,dtype=np.uint32))]);emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args()
 frozen={str(p):sha(p) for p in [a.executable,Path(__file__),Path(source.__file__)]};records=[];groups=values=rng_values=nonfinite=exact_data=0;maxabs=maxrel=0.;ih=hashlib.sha256();oh=hashlib.sha256()
 for index,c in enumerate(fixtures()):
  text=f"6 {c['seed']} {c['cache']}\n"+''.join(' '.join(map(str,[(step-1)%3,c['n'],c['p'],c['kr'],c['kc'],c['selected'][step-1],c['shuffle'],c['noise'],c['low'],c['high']]))+'\n' for step in range(1,7))
  ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],capture_output=True,text=True);assert run.returncode==0,(index,c,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes());expected=reference(c);diff=[]
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=expected[key];field=key.split('_',1)[1];groups+=1;values+=got.size
   if field.startswith(('tail','other')):rng_values+=got.size
   if got.shape!=want.shape or not np.allclose(got,want,rtol=3e-12 if field=='data' else 0,atol=3e-12 if field=='data' else 0,equal_nan=True):diff.append(key)
   if field=='data' and got.shape==want.shape:
    exact_data+=int(np.array_equal(got,want,equal_nan=True));nonfinite+=int(np.count_nonzero(~np.isfinite(want)));finite=np.isfinite(got)&np.isfinite(want)
    delta=abs(got[finite]-want[finite]);maxabs=max(maxabs,float(np.max(delta,initial=0)));maxrel=max(maxrel,float(np.max(delta/(1+abs(want[finite])),initial=0)))
  record=dict(index=index,config=c,differences=sorted(diff))
  if diff:record['failed_fields']={k:dict(source=expected[k].tolist(),native=actual[k].tolist()) for k in diff if k in actual and k in expected}
  records.append(record)
  if index%36==0:print(index+1,'bicluster stream workflows checked',flush=True)
 assert all(sha(p)==h for p,h in frozen.items())
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed',workflows=len(records),datasets=6*len(records),groups=groups,values=values,rng_values=rng_values,exact_data_groups=exact_data,source_nonfinite_data=nonfinite,max_absolute_data_error=maxabs,max_scaled_data_error=maxrel,records=records,failures=[r['index'] for r in records if r['differences']],sklearn=sklearn.__version__,numpy=np.__version__,inputs=frozen,input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
