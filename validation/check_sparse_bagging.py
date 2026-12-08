"""Bagging compressed designs, sampling, member responses, OOB and warm fits."""
from pathlib import Path
import io,hashlib,itertools,json,os,shutil,subprocess,sys,tempfile,warnings,copy
from collections import Counter
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.ensemble import BaggingClassifier,BaggingRegressor,AdaBoostClassifier,AdaBoostRegressor,GradientBoostingClassifier,GradientBoostingRegressor
from sklearn.ensemble._bagging import _generate_bagging_indices
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,ExtraTreeClassifier,ExtraTreeRegressor
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet,Perceptron,SGDRegressor
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier,DummyRegressor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/sparse_bagging'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def base_model(kind,code):
 if code<0:return None
 if kind==2:
  return [DecisionTreeClassifier(max_depth=2),ExtraTreeClassifier(max_depth=2),
   AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),n_estimators=3,learning_rate=.7),
   GradientBoostingClassifier(n_estimators=3,max_depth=2,learning_rate=.13),KNeighborsClassifier(n_neighbors=1,algorithm='brute'),
   DummyClassifier(),Perceptron(max_iter=7,tol=None,shuffle=True),MultinomialNB(alpha=.7)][code]
 models=[DecisionTreeRegressor(max_depth=2),ExtraTreeRegressor(max_depth=2),
  AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2),n_estimators=3,learning_rate=.7),
  GradientBoostingRegressor(n_estimators=3,max_depth=2,learning_rate=.13),KNeighborsRegressor(n_neighbors=1,algorithm='brute'),
  DummyRegressor(),LinearRegression(),Ridge(alpha=.7,solver='lsqr',tol=1e-12),
  ElasticNet(alpha=.05,l1_ratio=.3,tol=1e-10,max_iter=10000,warm_start=True),
  SGDRegressor(max_iter=7,tol=None,shuffle=True,learning_rate='constant',eta0=.03,alpha=.001,average=3)]
 model=models[code]
 if code==8:model.fit(np.tile(np.arange(1.,5.)[:,None],(1,5)),np.arange(1.,5.)**2)
 return model

def stage_payload(kind,seed,w,yr,yc,raw,q,count,model):
 f=io.StringIO()
 def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
 def check(a):f.write(str(np.size(a))+'\n');emit(a)
 f.write(str(count)+'\n')
 check([count,5,model._max_samples,model._max_features,model.n_classes_ if kind==2 else 0])
 if kind==2:check(model.classes_)
 seeds=np.random.RandomState(seed).randint(2147483647,size=count);check(seeds)
 query=csr_matrix(q)
 if kind==1:
  check(model.predict(query));check(model.predict(q));check(model.predict(raw));check([model.score(query,yr[:7],sample_weight=w[:7])])
 else:
  check(model.predict(query));check(model.predict(q));check(model.predict_proba(query));check(model.predict_proba(q));check(model.predict_proba(raw));check([model.score(query,yc[:7],sample_weight=w[:7])])
 if model.oob_score:
  check([model.oob_score_]);check(model.oob_prediction_ if kind==1 else model.oob_decision_function_)
 for b,child in enumerate(model.estimators_):
  selected,sampled=_generate_bagging_indices(int(seeds[b]),model.bootstrap_features,model.bootstrap,5,24,model._max_features,model._max_samples)
  assert np.array_equal(selected,model.estimators_features_[b])
  check(selected+1);check(sampled+1)
  if kind==2:check(child.classes_)
  method='predict_proba' if kind==2 and hasattr(child,'predict_proba') else 'predict'
  check(getattr(child,method)(query[:,selected]));check(getattr(child,method)(raw[:,selected]))
  if isinstance(child,(DecisionTreeRegressor,DecisionTreeClassifier)):
   t=child.tree_;check([t.node_count,t.max_depth,child.random_state])
   state=np.column_stack([t.children_left+1,t.children_right+1,np.where(t.children_left>=0,t.feature+1,-1),np.where(t.children_left>=0,t.threshold,0),t.impurity,t.weighted_n_node_samples,t.n_node_samples])
   if kind==1:state=np.column_stack([state,t.value[:,0,0]])
   check(state)
   if kind==2:check(t.value[:,0,:])
 return f.getvalue()

def oracle(path):
 specs=[(1,code,1,*rest) for code in range(-1,10) for rest in itertools.product([3,17],range(3),range(5),range(4))]
 specs += [(2,code,classes,*rest) for code in range(-1,8) for classes in [2,3] for rest in itertools.product([3,17],range(3),range(5),range(4))]
 accepted=0;rejected=[];notes=Counter();snapshots=0
 with path.open('w') as f:
  def emit(a,stream=f):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  def check(a):f.write(str(np.size(a))+'\n');emit(a)
  f.write('0000000000\n')
  for number,(kind,code,nclasses,seed,weighted,setting,storage) in enumerate(specs,1):
   rng=np.random.RandomState(seed);x=rng.uniform(.1,2.,size=(24,5));x[rng.uniform(size=x.shape)<.15]=0
   yc=(np.arange(24)%nclasses)*7-7
   if kind==2:x[:,0]=np.arange(24)%nclasses+.2+.1*rng.uniform(size=24)
   yr=2+.3*x[:,0]-.7*x[:,1]+2*x[:,4]+.2*rng.normal(size=24)
   w=(1+np.arange(24)%3).astype(float) if weighted else np.ones(24)
   if weighted==2:w[::5]=0
   q=rng.uniform(0,2,size=(7,5));q[0]=0
   raw=csr_matrix(x)
   if storage==2:
    ptr=[0];idx=[];data=[]
    for j in range(24):
     for k in range(raw.indptr[j+1]-1,raw.indptr[j]-1,-1):
      idx.extend([raw.indices[k]]*2);data.extend([raw.data[k]/2]*2)
     idx.append(0);data.append(0.);ptr.append(len(idx))
    raw=csr_matrix((np.array(data),np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=x.shape)
   features=raw.tocsc() if storage==1 else (x if storage==3 else raw)
   params=dict(n_estimators=4,random_state=seed)
   if setting==1:params.update(max_samples=16,max_features=5,bootstrap_features=True,oob_score=True)
   elif setting==2:params.update(bootstrap=False,max_samples=13,max_features=.6)
   elif setting==3:params.update(warm_start=True,max_features=2,max_samples=.65)
   elif setting==4:params.update(max_samples=3,max_features=3,oob_score=True)
   stages=[2,4,4,5] if setting==3 else [4]
   model=(BaggingRegressor if kind==1 else BaggingClassifier)(estimator=base_model(kind,code),**params)
   source_states=[];error=None
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    try:
     for count in stages:
      model.n_estimators=count;model.fit(features,yr if kind==1 else yc,sample_weight=w if weighted else None);source_states.append(copy.deepcopy(model))
    except ValueError as e:error=str(e)
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
   def entry(stream,success,counts):
    stream.write(' '.join(map(str,[kind,code,seed,nclasses,weighted,setting,storage,success,len(counts)]))+'\n')
    for a in [x,yr,yc,w,q]:emit(a,stream)
    stored=features if storage==1 else raw
    stream.write(str(stored.nnz)+'\n')
    for a in [stored.indptr+1,stored.indices+1,stored.data]:emit(a,stream)
   if error:
    assert any(word in error for word in ['sample_weight','worse than random','class','broadcast']),error
    rejected_path=OUT/f'rejected_{number}.txt'
    with rejected_path.open('w') as stream:
     stream.write('1\n');entry(stream,0,stages[:len(source_states)+1])
     for count,state in zip(stages,source_states):stream.write(stage_payload(kind,seed,w,yr,yc,raw,q,count,state))
     stream.write(str(stages[len(source_states)])+'\n')
    rejected.append(dict(case=number,path=str(rejected_path),sha256=sha(rejected_path),message=error));continue
   entry(f,1,stages);accepted+=1
   for count,model in zip(stages,source_states):
    snapshots+=1;f.write(stage_payload(kind,seed,w,yr,yc,raw,q,count,model))
   if number%300==0:print('Bagging source oracle',number,'/',len(specs),flush=True)
  f.seek(0);f.write(f'{accepted:010d}\n')
 summary=dict(configurations=len(specs),accepted=accepted,snapshots=snapshots,rejected=rejected,warnings=dict(notes),native_history='All member draws retained; Source warm properties expose only the latest batch.')
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

def column_oracle(path):
 cases=[]
 for seed in [3,17,6241]:
  rng=np.random.RandomState(seed)
  for width in [7,33,257]:
   ptr=np.arange(0,57,8,dtype=np.int32);idx=rng.randint(0,width,56,dtype=np.int32);data=rng.normal(size=56);data[:7]=[0.,-0.,np.nan,np.inf,-np.inf,1e308,-1e308]
   x=csr_matrix((data,idx,ptr),shape=(7,width))
   for count in [0,1,2,5,8,9,16,17,32,33,64,65,129,257]:
    columns=rng.randint(0,width,count,dtype=np.int32);cases.append((x,columns,x[:,columns]))
 with path.open('w') as f:
  def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel())+'\n')
  f.write(str(len(cases))+'\n')
  for x,columns,y in cases:
   f.write(f'{x.shape[0]} {x.shape[1]} {x.nnz} {len(columns)}\n')
   for a in [x.indptr+1,x.indices+1,x.data,columns+1]:emit(a)
   f.write(str(y.nnz)+'\n')
   for a in [y.indptr+1,y.indices+1,y.data]:emit(a)
 return len(cases)

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt');column_oracle(OUT/'column_reference.txt');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-sparse-bagging-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_sparse_bagging','test_sparse_column_gather','test_bagging','test_bagging_boosting','test_column_mixed','test_union_mixed','test_pipeline_mixed','test_sparse_adaboost']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 modules=['sklearn_sparse_indexing','sklearn_base_dispatch','sklearn_sparse_leaf_dispatch','sklearn_bagging','sklearn_feature_composition','sklearn_sparse_base_dispatch']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',OUT/'column_reference.txt',ROOT/'validation/results/sparse_adaboost/reference.txt',OUT/'source_summary.json',*[Path(v['path']) for v in summary['rejected']]]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','ensemble/_bagging.py','ensemble/_base.py','multioutput.py','multiclass.py','pipeline.py']]
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=summary,commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save();return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kwargs)
 def compact(p):
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_sparse_bagging.f90').read_text().replace('program test_sparse_bagging','program test_sparse_bagging\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-bagging-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'sparse bagging native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libsparse-bagging-consumer.a'));assert len(archives)==1
 result['artifacts']={}
 for p,name in [(archives[0],'dependency.a'),*[(p,p.name) for p in (consumer/'build').rglob('*.mod')],(shim,'windows_locale_copy.o')]:
  target=deps/name;shutil.copy2(p,target);compact(p);compact(target);result['artifacts'][str(target)]=sha(target)
 for p in (consumer/'build').rglob('*.exe'):record(p)
 print('fresh fpm package PASS',flush=True)
 for name in ['checked','optimized']:
  folder=work/name;folder.mkdir(exist_ok=True);r=dict(status='running',tests=[],guards=[],interfaces={});result['profiles'][name]=r;save()
  flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
  checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
  with (OUT/(name+'.log')).open('w') as log:
   for module in modules:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module;r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_sparse_bagging':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_sparse_column_gather':commands += [[exe,OUT/'column_reference.txt']]
    if test=='test_sparse_adaboost':commands += [[exe,ROOT/'validation/results/sparse_adaboost/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_sparse_bagging':
     for mode,message in [('empty','must be nonempty'),('width','feature count mismatch'),('weights','weights must be finite'),('unfitted','not fitted'),('oob_without_bootstrap','OOB scoring requires bootstrap'),('warm_oob','OOB scoring forbids warm_start'),('unsupported_sparse','no native CSR fit bridge')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   exe=folder/'test_sparse_bagging.exe'
   for rejected in summary['rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    assert p.returncode and any(message in p.stdout for message in ['no better than random','no native weighted fit','at least two classes','retain at least two classes','training split is missing classes','OOB probability class shape mismatch']) and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('Sparse bagging final PASS',flush=True)

if __name__=='__main__':main()
