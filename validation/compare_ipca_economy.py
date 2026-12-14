"""Raw Source IncrementalPCA fit and intermediate partial_fit states."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.decomposition import IncrementalPCA
import sklearn,sklearn.decomposition._incremental_pca as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['metadata','components','mean','var','singular','variance','ratio','noise','train','query','inverse']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',required=True,type=Path);ap.add_argument('--report',required=True,type=Path);a=ap.parse_args();cases=[]
 for seed in [0,7,42]:
  for n,p in [(23,4),(17,13),(7,3),(129,1)]:
   for kind in ['regular','zero','duplicate','offset']:
    rng=np.random.RandomState(seed+n+p);x=rng.normal(size=(n,p));q=rng.normal(size=(3,p))
    if kind=='zero':x[:]=0
    if kind=='duplicate' and p>1:x[:,-1]=x[:,0];q[:,-1]=q[:,0]
    if kind=='offset':x=x*.03+1.e7;q=q*.03+1.e7
    for k in sorted({1,min(3,p)}):
     for white in [False,True]:
      for mode in [0,1,2]:
       counts=[] if mode==0 else [max(k,4),1,n-max(k,4)-1] if mode==1 else [k,n-k]
       if min(counts or [1])<1:continue
       model=IncrementalPCA(n_components=k,batch_size=max(k,5),whiten=white);expected=[]
       with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        def save():
         z=model.transform(q);expected.append(dict(metadata=[model.n_samples_seen_,p,k,getattr(model,'batch_size_',0)],components=model.components_.copy(),mean=model.mean_.copy(),var=model.var_.copy(),singular=model.singular_values_.copy(),variance=model.explained_variance_.copy(),ratio=model.explained_variance_ratio_.copy(),noise=[model.noise_variance_],train=model.transform(x),query=z,inverse=model.inverse_transform(z)))
        if mode==0:model.fit(x);save()
        else:
         first=0
         for size in counts:model.partial_fit(x[first:first+size]);first+=size;save()
       payload=f'{n} {p} 3 {k} {max(k,5)} {int(white)} {int(mode!=0)} {len(counts)}\n'+(' '.join(map(str,counts))+'\n' if counts else '')+' '.join(map(str,x.ravel(order='F')))+'\n'+' '.join(map(str,q.ravel(order='F')))+'\n'
       label=dict(seed=seed,n=n,p=p,kind=kind,k=k,whiten=white,mode=mode);cases.append((payload,label,expected))
 differences=[];groups=states=0;max_errors={};completed=0
 while completed<len(cases):
  chunk=cases[completed:completed+16];proc=subprocess.run([str(a.executable)],input=''.join(c[0] for c in chunk),text=True,capture_output=True);rows=proc.stdout.splitlines();position=0;id=0
  for _,label,expected in chunk:
   for step,want in enumerate(expected):
    assert position+12<=len(rows),(label,step,proc.returncode,proc.stderr[-1500:]);lines=rows[position:position+12];position+=12;id+=1;states+=1;assert lines[0]==f'CASE {id}'
    for field,line in zip(FIELDS,lines[1:]):
     actual=np.fromstring(line,sep=' ');target=np.asarray(want[field]).ravel(order='F');groups+=1
     passed=actual.shape==target.shape and (np.array_equal(actual,target) if field=='metadata' else np.allclose(actual,target,rtol=3.e-8,atol=3.e-8,equal_nan=True))
     finite=np.isfinite(actual)&np.isfinite(target) if actual.shape==target.shape else np.zeros(0,dtype=bool)
     error=float(np.max(abs(actual[finite]-target[finite])/(1+abs(target[finite])),initial=0)) if finite.any() else 0.
     max_errors[field]=max(max_errors.get(field,0),error)
     if not passed:differences.append(dict(case=label,step=step,field=field,max_scaled_error=error))
  assert proc.returncode==0 and position==len(rows),(proc.returncode,proc.stderr[-1500:]);completed+=len(chunk)
 report=dict(configurations=len(cases),states=states,groups=groups,strict_parity=not differences,difference_groups=len(differences),differences=differences,max_scaled_errors=max_errors,sklearn=sklearn.__version__,numpy=np.__version__,source_sha256=sha(source.__file__),validator_sha256=sha(__file__),executable_sha256=sha(a.executable),input_sha256=hashlib.sha256(''.join(c[0] for c in cases).encode()).hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='differences'},indent=2))
if __name__=='__main__':main()
