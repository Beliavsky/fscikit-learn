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
 for mode,method,borrowed,warm,shuffle in itertools.product(range(6),['cd','lars'],range(2),range(2),range(2)):
  configs.append(dict(mode=mode,method=method,borrowed=borrowed,warm=warm,shuffle=shuffle,kind='regular',wide=False,alpha=.2,limit=2,switch=0))
 for mode,method,kind,wide in itertools.product(range(6),['cd','lars'],['zero','constant','regular'],range(2)):
  configs.append(dict(mode=mode,method=method,borrowed=1,warm=0,shuffle=wide,kind=kind,wide=wide,alpha=100.,limit=2,switch=0))
 for mode,method,switch,warm in itertools.product([1,2],['cd','lars'],[1,2],range(2)):
  configs.append(dict(mode=mode,method=method,borrowed=1,warm=warm,shuffle=1,kind='regular',wide=False,alpha=100.,limit=2,switch=switch))
 for mode,borrowed,shuffle in itertools.product(range(6),range(2),range(2)):
  configs.append(dict(mode=mode,method='cd',borrowed=borrowed,warm=0,shuffle=shuffle,kind='regular',wide=True,alpha=.2,limit=0,switch=0))
 for mode,(method,pd,pc) in itertools.product([0,1,2,5],[('cd',1,0),('cd',0,1),('cd',1,1),('lars',1,0)]):
  configs.append(dict(mode=mode,method=method,borrowed=1,warm=1,shuffle=1,kind='regular',wide=True,alpha=.2,limit=2,switch=0,pd=pd,pc=pc))
 for mode,shuffle in itertools.product(range(6),range(2)):
  configs.append(dict(mode=mode,method='cd',borrowed=1,warm=0,shuffle=shuffle,kind='regular',wide=True,alpha=.2,limit=2,switch=0,auto=True))
 for number,c in enumerate(configs):
  c.update(seed=[0,42,4294967295][number%3],cache=number%2,action=[-1,0,1,2][number%4],route=2 if c['mode']==2 else number%2,batch=[1,3,20][number%3])
  yield c

def fixture(c):
 n,p=(4,7) if c['wide'] else (8,4);k=0 if c.get('auto') else p+2 if c['kind']!='regular' else 3
 rng=np.random.RandomState(51);x=rng.normal(size=(n,p));q=rng.normal(size=(3,p));d=rng.normal(size=(k,p))
 if c['kind']=='zero':x[:]=0
 if c['kind']=='constant':x[:]=1
 if c.get('pd',0):d=abs(d)
 return x,q,d

def payload(c,x,q,d):
 n,p=x.shape;k=d.shape[0]
 header=[n,p,k,c['mode'],c['limit'],c['seed'],c['borrowed'],c['cache'],c['warm'],c.get('pd',0),c.get('pc',0),c['action'],c['shuffle'],c['batch'],c['switch'],c['route'],c['method'],c['alpha']]
 return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(t,'.17g') for t in a.ravel(order='F')) for a in [x,q,d])+'\n'

def reference(c,x,q,d):
 from sklearn.decomposition import MiniBatchDictionaryLearning,MiniBatchSparsePCA,dict_learning_online
 rng=np.random.RandomState(c['seed']);other=np.random.RandomState(123)
 if c['cache']:rng.normal()
 out={};events=[]
 def callback(frame):
  i=frame['i'];dictionary=frame['dictionary'];m=frame['self']
  if c['action']==1 and i==0:dictionary*=.99
  draw=rng.normal() if c['action']==2 else 0.
  events.append([i,frame['batch_cost'],np.sum(dictionary),np.sum(m._A),np.sum(m._B),draw])
 kw=dict(n_components=d.shape[0] or None,alpha=c['alpha'],max_iter=c['limit'],tol=0.,max_no_improvement=None,
   batch_size=c['batch'],shuffle=bool(c['shuffle']),random_state=rng if c['borrowed'] else 7,callback=callback if c['action']>=0 else None)
 extra=dict(dict_init=d.copy(order='C') if c['warm'] else None,positive_dict=bool(c.get('pd',0)),positive_code=bool(c.get('pc',0)))
 if c['mode'] in [1,2]:model=MiniBatchDictionaryLearning(**kw,**extra,fit_algorithm=c['method'],transform_algorithm='lasso_'+c['method'],transform_alpha=c['alpha'])
 elif c['mode'] in [3,4]:model=MiniBatchSparsePCA(**kw,method=c['method'])
 ops=[[3,4,2,4,3,2,4,3],[1,2,2,4,1,2,4,1],[2,2,4,2,3,2,4,2]][c['route']]
 def emit(name,a):out[prefix+name]=np.asarray(a).ravel(order='F').tolist()
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for step,op in enumerate(ops,1):
   prefix=f'{step}_';events.clear();state=(other if c['switch']==1 and step>1 else rng) if c['borrowed'] else 7
   if c['mode'] in [0,5]:
    result=dict_learning_online(x,**dict(kw,random_state=state),**extra,method=c['method'],return_code=c['mode']==0)
    if c['mode']==0:code,components=result;emit('result',code)
    else:components=result
    emit('components',components)
   elif c['mode'] in [1,2]:
    model.set_params(random_state=state)
    if op==1:model.fit(x)
    elif op==2:model.partial_fit(x)
    elif op==3:emit('result',model.fit_transform(x))
    else:emit('result',model.transform(q))
    emit('components',model.components_);emit('a',model._A);emit('b',model._B)
    emit('meta',[model.n_steps_,getattr(model,'n_iter_',0),model.n_features_in_,model._n_components,model._batch_size])
    emit('convergence',[np.nan if getattr(model,'_ewa_cost',None) is None else model._ewa_cost,np.nan if getattr(model,'_ewa_cost_min',None) is None else model._ewa_cost_min,getattr(model,'_no_improvement',0)])
   else:
    model.set_params(random_state=state)
    if c['mode']==3:emit('result',model.fit_transform(x))
    else:model.fit(x)
    emit('components',model.components_);emit('mean',model.mean_);emit('meta',[model.n_iter_,model.n_features_in_,model.n_components_])
    z=model.transform(q);emit('query',z);emit('inverse',model.inverse_transform(z))
   emit('events',np.asarray(events).T if events else np.empty((6,0)))
   for j in range(1,4):
    emit('tail'+str(j),[rng.normal(),rng.uniform(),float(rng.randint(0,2**32,dtype=np.uint32))])
    emit('other'+str(j),[other.normal(),other.uniform(),float(other.randint(0,2**32,dtype=np.uint32))])
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
 binary=sha(a.executable);errors={};records=[];certificates=[];groups=0;ih=hashlib.sha256();oh=hashlib.sha256()
 for number,c in enumerate(cases()):
  x,q,d=fixture(c);text=payload(c,x,q,d);ih.update(text.encode())
  expected=reference(c,x,q,d)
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
   if field.startswith(('tail','other')):good=np.allclose(got[:1],want[:1],rtol=1e-14,atol=1e-14) and np.array_equal(got[1:],want[1:])
   elif field=='meta':good=np.array_equal(got,want)
   else:good=np.allclose(got,want,rtol=3e-8,atol=3e-8,equal_nan=True)
   errors[field]=max(errors.get(field,0),float(np.max(abs(got-want),initial=0)))
   if not good:diff.append(key)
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
  if number%40==0:print(number+1,'online dictionary shared-stream configurations checked',flush=True)
 assert binary==sha(a.executable)
 report=dict(status=('passed_with_roundoff_certificates' if certificates else 'passed') if not any(r['differences'] for r in records) else 'failed',configurations=len(records),operations=8*len(records),groups=groups,
  roundoff_certificates=certificates,max_absolute_errors=errors,failures=[r for r in records if r['differences']],records=records,native_sha256=binary,validator_sha256=sha(__file__),
  versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),sources={p:sha(p) for p in [source.__file__,pca_source.__file__]},input_sha256=ih.hexdigest(),output_sha256=oh.hexdigest())
 a.report.write_text(json.dumps(report,indent=2)+'\n');print(report['status'],len(records),'configurations;',report['operations'],'operations;',len(report['failures']),'differences',flush=True)
 assert not report['failures'],report['failures'][:3]
if __name__=='__main__':main()
