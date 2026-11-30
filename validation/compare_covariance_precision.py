"""Stored/lazy covariance precision, scores and refits against actual sklearn."""
import argparse,hashlib,json,subprocess,warnings
from pathlib import Path
import numpy as np
import sklearn,scipy
from sklearn.covariance import EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS
import sklearn.covariance._empirical_covariance as empirical_source
import sklearn.covariance._shrunk_covariance as shrinkage_source

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--exe',required=True,type=Path);ap.add_argument('--report',required=True,type=Path)
 a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 paths=[a.exe,Path(__file__),Path(empirical_source.__file__),Path(shrinkage_source.__file__)]
 frozen={str(p.resolve()):sha(p) for p in paths};lines=[];cases=[];warns=0
 for seed in [7,42,2026]:
  rng=np.random.default_rng(seed)
  for n,p in [(31,1),(31,4),(67,7)]:
   for data in ['normal','shifted','diagonal_singular','zeros','constant','scaled']:
    x=rng.normal(size=(n,p));query=rng.normal(size=(5,p))
    if data=='shifted':x+=np.arange(p)+3;query+=np.arange(p)+3
    if data=='diagonal_singular':x[:,-1]=0;query[:,-1]=0
    if data=='zeros':x[:]=0
    if data=='constant':x[:]=np.arange(p)+2
    if data=='scaled':x*=np.linspace(.2,3,p);query*=np.linspace(.2,3,p)
    for centered in [False,True]:
     for stored in [False,True]:
      for kind,cls in enumerate([EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS],1):
       with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');m=cls(assume_centered=centered,store_precision=not stored).fit(x)
        m.set_params(store_precision=stored);m.fit(x);precision=m.get_precision()
        comparison=m.covariance_+np.fromfunction(lambda i,j:(i-j+1)/10,(p,p))
        errors=[m.error_norm(comparison,norm=norm,scaling=scaling,squared=squared)
                for norm in ['frobenius','spectral'] for scaling in [False,True] for squared in [False,True]]
        expected=[m.location_,m.covariance_,precision,m.mahalanobis(query),m.score(query),errors]
       warns+=len(caught);cases.append(((seed,n,p,data,centered,stored,kind),stored,expected))
       lines += [f'{kind} {n} {p} 5 {int(centered)} {int(stored)}']
       lines += [' '.join(map(str,row)) for row in np.vstack([x,query])]
 proc=subprocess.run([str(a.exe.resolve())],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=240)
 assert proc.returncode==0,(proc.stdout[-2000:],proc.stderr)
 rows=iter(proc.stdout.splitlines());values=0;maximum=0.;by_model={}
 def compare(got,want,label):
  nonlocal values,maximum
  got=np.asarray(got);want=np.asarray(want)
  assert got.shape==want.shape,(label,got.shape,want.shape)
  assert np.allclose(got,want,rtol=3e-9,atol=3e-10,equal_nan=True),(label,got,want)
  finite=np.isfinite(got)&np.isfinite(want)
  if finite.any():maximum=max(maximum,float(np.max(np.abs(got[finite]-want[finite]))))
  values+=got.size
 vector=lambda:np.fromstring(next(rows),sep=' ')
 for label,stored,want in cases:
  p=label[2];assert int(next(rows))==stored,label
  got=[vector(),np.array([vector() for _ in range(p)]),np.array([vector() for _ in range(p)]),vector(),float(next(rows)),np.array([float(next(rows)) for _ in range(8)])]
  for actual,expected in zip(got,want):compare(actual,expected,label)
  by_model[label[-1]]=by_model.get(label[-1],0)+1
 assert next(rows,None) is None
 assert all(sha(p)==digest for p,digest in frozen.items())
 report=dict(verification_complete=True,sklearn=sklearn.__version__,scipy=scipy.__version__,cases=len(cases),values_checked=values,max_absolute_error=maximum,warning_count=warns,accepted_by_model=by_model,inputs_sha256=frozen)
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))

if __name__=='__main__':main()
