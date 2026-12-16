"""Shared RandomState objects in batch dictionary learning and SparsePCA."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings,stat
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np,scipy,sklearn
from sklearn.decomposition import dict_learning,DictionaryLearning,SparsePCA
import sklearn.decomposition._dict_learning as source
import sklearn.decomposition._sparse_pca as pca_source
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def cases():
 configs=[]
 for mode,method,borrowed,init,over in itertools.product(range(5),['cd','lars'],range(2),[0,3],range(2)):
  configs.append(dict(mode=mode,method=method,borrowed=borrowed,init=init,over=over,kind='regular',wide=False,alpha=.2,limit=6))
 for mode,method,kind,wide in itertools.product(range(5),['cd','lars'],['zero','constant','regular'],range(2)):
  configs.append(dict(mode=mode,method=method,borrowed=1,init=0,over=1,kind=kind,wide=wide,alpha=100.,limit=6))
 for mode,method,init in itertools.product(range(5),['cd','lars'],[1,2]):
  configs.append(dict(mode=mode,method=method,borrowed=1,init=init,over=0,kind='regular',wide=False,alpha=.2,limit=3))
 for mode,borrowed,init in itertools.product(range(5),range(2),[0,3]):
  configs.append(dict(mode=mode,method='cd',borrowed=borrowed,init=init,over=0,kind='regular',wide=True,alpha=.2,limit=0))
 for mode,(method,pd,pc) in itertools.product(range(3),[('cd',1,0),('cd',0,1),('cd',1,1),('lars',1,0)]):
  configs.append(dict(mode=mode,method=method,borrowed=1,init=3,over=1,kind='regular',wide=True,alpha=.2,limit=6,pd=pd,pc=pc))
 for number,c in enumerate(configs):
  c.update(seed=[0,42,4294967295][number%3],cache=number%2,action=number%3-1 if c['mode']<3 else -1)
  yield c

def fixture(c):
 n,p=(4,7) if c['wide'] else (8,4);k=p+2 if c['over'] else 2
 rng=np.random.RandomState(51);x=rng.normal(size=(n,p));q=rng.normal(size=(3,p));u=rng.normal(size=(n,k));v=rng.normal(size=(k,p))
 if c['kind']=='zero':x[:]=0
 if c['kind']=='constant':x[:]=1
 if c.get('pc',0):u=abs(u)
 if c.get('pd',0):v=abs(v)
 return x,q,u,v

def payload(c,x,q,u,v):
 n,p=x.shape;k=v.shape[0]
 header=[n,p,k,c['mode'],c['limit'],c['seed'],c['borrowed'],c['cache'],c['init'],c.get('pd',0),c.get('pc',0),c['action'],c['method'],c['alpha']]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(t,'.17g') for t in a.ravel(order='F')) for a in [x,q,u,v])+'\n'

def reference(c,x,q,u,v):
 rng=np.random.RandomState(c['seed'])
 if c['cache']:rng.normal()
 state=rng if c['borrowed'] else 7;out={};events=[]
 def callback(frame):
  i=frame['ii'];code=frame['code'];dictionary=frame['dictionary'];errors=frame['errors']
  if c['action']==1 and i==0:dictionary*=.99;errors[0]*=1.001
  events.append([i,errors[-1],np.sum(code),np.sum(dictionary),np.sum(errors)])
 kw=dict(n_components=v.shape[0],alpha=c['alpha'],max_iter=c['limit'],tol=0.,random_state=state)
 # Choose Source initializer layouts that copy inside _dict_learning, matching
 # native value-owned initializer fields. NumPy aliasing is a separate contract.
 d=v.copy(order='C') if c['init']&1 else None;code=u.copy(order='F' if c['mode']>=3 else 'C') if c['init']&2 else None
 extra=dict(dict_init=d,code_init=code,positive_dict=bool(c.get('pd',0)),positive_code=bool(c.get('pc',0)),callback=callback if c['action']>=0 else None)
 if c['mode'] in [1,2]:model=DictionaryLearning(**kw,**extra,fit_algorithm=c['method'],transform_algorithm='lasso_'+c['method'],transform_alpha=c['alpha'])
 elif c['mode']>=3:model=SparsePCA(**kw,method=c['method'],U_init=code,V_init=d)
 def emit(name,a):out[prefix+name]=np.asarray(a).ravel(order='F').tolist()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for iteration in range(1,4):
   events.clear();prefix=f'{iteration}_'
   if c['mode']==0:
    result,components,errors,nt=dict_learning(x,**kw,**extra,method=c['method'],return_n_iter=True)
    emit('code',result);emit('components',components);emit('errors',errors);emit('meta',[nt,v.shape[0]])
   else:
    if c['mode'] in [1,3]:emit('code',model.fit_transform(x))
    else:model.fit(x)
    emit('components',model.components_);emit('errors',model.error_)
    emit('meta',[model.n_iter_,model.n_features_in_] if c['mode']<3 else [model.n_iter_,model.n_components_,model.n_features_in_])
    z=model.transform(q);emit('query',z)
    if c['mode']>=3:emit('mean',model.mean_);emit('inverse',model.inverse_transform(z))
   emit('events',np.asarray(events).T if events else np.empty((5,0)))
   for j in range(1,4):emit('tail'+str(j),[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))])
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 binary=sha(a.executable);errors={};records=[];certificates=[];groups=0;ih=hashlib.sha256();oh=hashlib.sha256()
 for number,c in enumerate(cases()):
  x,q,u,v=fixture(c);text=payload(c,x,q,u,v);ih.update(text.encode())
  expected=reference(c,x,q,u,v)
  run=subprocess.run([str(a.executable)],input=text,text=True,capture_output=True);oh.update(run.stdout.encode())
  actual={}
  if run.returncode==0:
   for line in run.stdout.splitlines():
    k,*values=line.split();actual[k]=np.array(values,dtype=float)
  diff=[]
  if actual.keys()!=expected.keys():diff.append('fields')
  for key in actual.keys()&expected.keys():
   got=actual[key];want=np.asarray(expected[key]);field=key.split('_',1)[1];groups+=1
   if got.shape!=want.shape:diff.append(key);continue
   if field.startswith('tail'):good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
   elif field=='meta':good=np.array_equal(got,want)
   else:good=np.allclose(got,want,rtol=3e-8,atol=3e-8,equal_nan=True)
   errors[field]=max(errors.get(field,0),float(np.max(abs(got-want),initial=0)))
   if not good:diff.append(key)
  # A last-iteration objective increase of a few ulps can suppress only the
  # final callback in Source. Certify that trace difference without relaxing
  # fitted values, iteration counts, objective history, or random-state tails.
  event_keys=[key for key in diff if key.endswith('_events')]
  if diff and set(diff)==set(event_keys):
   for key in event_keys:
    prefix=key.split('_',1)[0]+'_';native=actual[key].reshape(-1,5);wanted=np.asarray(expected[key]).reshape(-1,5)
    common=min(len(native),len(wanted));nt=actual[prefix+'meta'][0]
    left=actual[prefix+'errors'];right=np.asarray(expected[prefix+'errors'])
    bound=64*np.finfo(float).eps*max(x.shape[0],x.shape[1],v.shape[0])*(1+max(abs(left[-1]),abs(right[-1])))
    good=(common>=1 and abs(len(native)-len(wanted))==1 and nt==c['limit'] and len(left)==len(right)==nt
      and np.allclose(native[:common],wanted[:common],rtol=3e-8,atol=3e-8)
      and abs(left[-1]-left[-2])<=bound and abs(right[-1]-right[-2])<=bound)
    extra=native[common:] if len(native)>common else wanted[common:]
    good=good and len(extra)==1 and extra[0,0]==nt-1 and (nt-1)%5==0 and abs(extra[0,1]-left[-1])<=bound
    if good:
     certificates.append(dict(case=number,field=key,kind='final_callback_at_roundoff_stopping_boundary',budget=bound,
       native_last_objectives=left[-2:].tolist(),source_last_objectives=right[-2:].tolist(),
       native_events=native.tolist(),source_events=wanted.tolist(),all_other_fields_and_rng_tails_strict=True))
     diff.remove(key)
  if not diff:
   for suffix in ['.in','.out','.expected.json','.stderr']:
    old=a.report.with_name(a.report.stem+'_case_'+str(number)).with_suffix(suffix)
    if old.exists():
     assert old.resolve().parent==a.report.resolve().parent and not old.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT
     old.unlink()
  records.append(dict(index=number,config=c,differences=sorted(diff),returncode=run.returncode))
  if diff:
   dest=a.report.with_name(a.report.stem+'_case_'+str(number))
   dest.with_suffix('.in').write_text(text);dest.with_suffix('.out').write_text(run.stdout)
   dest.with_suffix('.expected.json').write_text(json.dumps(expected,indent=2));dest.with_suffix('.stderr').write_text(run.stderr)
  if number%40==0:print(number+1,'dictionary shared-stream configurations checked',flush=True)
 assert binary==sha(a.executable)
 report=dict(status=('passed_with_roundoff_certificates' if certificates else 'passed') if not any(r['differences'] for r in records) else 'failed',configurations=len(records),fits=3*len(records),groups=groups,
  roundoff_certificates=certificates,max_absolute_errors=errors,failures=[r for r in records if r['differences']],records=records,native_sha256=binary,validator_sha256=sha(__file__),
  versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),sources={p:sha(p) for p in [source.__file__,pca_source.__file__]},input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations;',report['fits'],'fits;',len(report['failures']),'differences',flush=True)
 assert not report['failures'],report['failures'][:3]
if __name__=='__main__':main()
