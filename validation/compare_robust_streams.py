"""Shared FastMCD/MinCovDet/EllipticEnvelope RNG state against sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,stat,subprocess,warnings
import numpy as np
import sklearn,scipy
from sklearn.covariance import MinCovDet,EllipticEnvelope,fast_mcd
import sklearn.covariance._robust_covariance as source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
shapes=[(31,1),(8193,1),(65,2),(129,4),(501,2),(1000,3),(1499,2),(1500,2),(1501,2),(1801,2)]

def fixtures():
 for number,((n,p),seed,fraction,center) in enumerate(itertools.product(shapes,[0,42,4294967295],[0.,.7,1.],range(2))):
  g=np.random.RandomState(number+91);x=g.normal(size=(n,p))@(np.eye(p)+.15*np.tril(np.ones((p,p)),-1));q=g.normal(size=(7,p))*2
  if number%3==1:x[:n//8]=x[:n//8]*2+8
  if number%3==2:x=x*np.arange(1,p+1)+np.arange(p)+1;q=q*np.arange(1,p+1)+np.arange(p)+1
  if p==1 and number%11==0:x=np.round(x,1)
  selected=[[1,1,1,1],[1,2,0,1],[0,1,2,2]][number%3]
  yield dict(n=n,p=p,seed=seed,fraction=fraction,center=center,store=number%2,cache=(number//3)%2,contamination=[.05,.2,.4][number%3],pattern=number%3,selected=selected),x,q

def reference(c,x,q):
 rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:rng.normal()
 expected={};fraction=c['fraction'] or None
 model=MinCovDet(support_fraction=fraction,assume_centered=bool(c['center']),store_precision=bool(c['store']))
 env=EllipticEnvelope(support_fraction=fraction,assume_centered=bool(c['center']),store_precision=bool(c['store']),contamination=c['contamination'])
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for step,selected in enumerate(c['selected'],1):
   state=[7,rng,other][selected];prefix=f'{step}_'
   def emit(key,a):expected[prefix+key]=np.asarray(a).ravel(order='F')
   if step==1:
    location,covariance,support,dist=fast_mcd(x,support_fraction=fraction,random_state=state)
    emit('location',location);emit('covariance',covariance);emit('support',support.astype(int));emit('dist',dist)
   else:
    current=model if step==2 else env;current.set_params(random_state=state)
    if step==4:emit('training_labels',current.fit_predict(x));emit('training_decision',current.decision_function(x))
    else:current.fit(x)
    for key in ['raw_location','raw_covariance','location','covariance','dist']:emit(key,getattr(current,key+'_'))
    for key in ['raw_support','support']:emit(key,getattr(current,key+'_').astype(int))
    emit('precision',current.get_precision())
    if step==2:emit('query_dist',current.mahalanobis(q))
    else:
     emit('score_samples',current.score_samples(q));emit('decision',current.decision_function(q));emit('labels',current.predict(q));emit('offset',[current.offset_])
   for j in range(1,4):
    emit('tail'+str(j),[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))])
    emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return expected

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);ap.add_argument('--workflow',type=int);a=ap.parse_args();binary=sha(a.executable);records=[];maxerr={};groups=0;certificates=[];ih=hashlib.sha256();oh=hashlib.sha256()
 for number,(c,x,q) in enumerate(fixtures()):
  if a.workflow is not None and a.workflow!=number:continue
  header=[c[k] for k in ['n','p']]+[len(q),c['seed'],c['cache'],c['center'],c['store'],4,c['fraction'],c['contamination']]
  text=' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.vstack([x,q]))+''.join(f'{op} {selected}\n' for op,selected in enumerate(c['selected']))
  ih.update(text.encode());inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out');inp.write_text(text)
  run=subprocess.run([str(a.executable),str(inp),str(out)],text=True,capture_output=True);assert run.returncode==0,(c,run.stdout,run.stderr)
  actual={key:np.asarray(values,dtype=float) for key,*values in map(str.split,out.read_text().splitlines())};oh.update(out.read_bytes());expected=reference(c,x,q);diff=[]
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=expected[key];field=key.split('_',1)[1];groups+=1
   if got.shape!=want.shape:diff.append(key);continue
   exact=field.startswith(('tail','other')) or 'support' in field or field.endswith('labels')
   good=np.allclose(got,want,rtol=0 if exact else 3e-7,atol=0 if exact else 3e-7,equal_nan=True)
   if not good and field=='training_labels':
    prefix=key.split('_',1)[0]+'_';indices=np.flatnonzero(got!=want)
    native_margin=actual[prefix+'training_decision'];source_margin=expected[prefix+'training_decision']
    scale=max(1.,abs(actual[prefix+'offset'][0]),abs(expected[prefix+'offset'][0]));bound=64*np.finfo(float).eps*max(1,c['p'])*scale
    replay=EllipticEnvelope(store_precision=True);replay.n_features_in_=c['p'];replay.location_=actual[prefix+'location'].copy()
    replay.covariance_=actual[prefix+'covariance'].reshape((c['p'],c['p']),order='F').copy(order='C')
    replay.precision_=actual[prefix+'precision'].reshape((c['p'],c['p']),order='F').copy(order='C');replay.offset_=actual[prefix+'offset'][0]
    replay_labels=replay.predict(x);replay_margin=replay.decision_function(x)
    good=bool(np.all(abs(native_margin[indices])<=bound) and np.all(abs(source_margin[indices])<=bound) and np.array_equal(replay_labels[indices],got[indices]) and np.all(abs(replay_margin[indices]-native_margin[indices])<=bound))
    if good:certificates.append(dict(workflow=number,config=c,field=key,rows=indices.tolist(),source_labels=want[indices].tolist(),native_labels=got[indices].tolist(),source_margins=source_margin[indices].tolist(),native_margins=native_margin[indices].tolist(),source_replay_labels=replay_labels[indices].tolist(),source_replay_margins=replay_margin[indices].tolist(),roundoff_bound=bound))
   if not good:diff.append(key)
   finite=np.isfinite(got)&np.isfinite(want);maxerr[field]=max(maxerr.get(field,0),float(np.max(abs(got[finite]-want[finite]),initial=0)))
  records.append(dict(index=number,config=c,differences=sorted(diff)))
  if diff:
   dest=a.report.with_name(a.report.stem+'_case_'+str(number));dest.with_suffix('.in').write_text(text);dest.with_suffix('.out').write_bytes(out.read_bytes());dest.with_suffix('.expected.json').write_text(json.dumps({k:v.tolist() for k,v in expected.items()},indent=2))
  if not diff:
   for suffix in ['.in','.out','.expected.json']:
    old=a.report.with_name(a.report.stem+'_case_'+str(number)).with_suffix(suffix)
    if old.exists():
     assert old.resolve().parent==a.report.resolve().parent and not old.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT;old.unlink()
  if number%12==0:print(number+1,'robust stream workflows checked',flush=True)
 assert sha(a.executable)==binary
 report=dict(status='failed' if any(r['differences'] for r in records) else 'passed_with_certified_boundaries' if certificates else 'passed',workflows=len(records),fits=4*len(records),groups=groups,records=records,failures=[r['index'] for r in records if r['differences']],max_absolute_errors=maxerr,boundary_certificates=certificates,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),native_sha256=binary,validator_sha256=sha(__file__),source_sha256=sha(source.__file__),input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'workflows',len(report['failures']),'differences',flush=True);assert not report['failures'],report['failures'][:10]
if __name__=='__main__':main()
