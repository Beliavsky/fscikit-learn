"""Sparse CART/ExtraTree fitting against pinned sklearn 1.6.1."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,shutil
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn import tree
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/sparse_tree_fit'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def oracle(path):
 cases=[]
 for seed in [17,18]:
  for kind in [1,2,5,6]:
   for outputs in [1,2,3]:
    for setting in range(4 if kind<=2 else 3):
     for control in ([0,1,2] if outputs==1 else [0,1]):
      for storage in range(4):cases.append((kind,seed,outputs,setting,control,storage))
 with path.open('w') as f:
  f.write(str(len(cases))+'\n')
  def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for kind,seed,outputs,setting,control,storage in cases:
   rng=np.random.RandomState(seed);x=rng.normal(size=(24,5));x[rng.uniform(size=x.shape)<.7]=0
   yr=1+rng.uniform(0,5,size=(24,3));yc=np.column_stack([np.arange(24)%3,(np.arange(24)//2)%2,(np.arange(24)//3)%4])
   if control==2:yc[:,0]=np.arange(24)%2
   q=x[[0,2,5,8,11,14,17,20,23]].copy();q[0]=0;w=1+np.arange(24)%3;w=w.astype(float);w[::7]=0
   ptr=[0];indices=[];values=[]
   for row in x:
    cols=range(5) if storage==0 else range(4,-1,-1)
    for j in cols:
     if storage==0 and row[j]==0:continue
     if storage>=2:indices.extend([j,j]);values.extend([.25*row[j],.75*row[j]])
     else:indices.append(j);values.append(row[j])
    ptr.append(len(indices))
   features=csr_matrix((np.array(values),np.array(indices,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=x.shape)
   if storage==3:
    features=features.tocsc()
    for j in range(5):
     first,last=features.indptr[j:j+2];features.indices[first:last]=features.indices[first:last][::-1];features.data[first:last]=features.data[first:last][::-1]
   classifier=kind>2
   kwargs=dict(max_depth=4,random_state=seed,criterion=(['gini','entropy','log_loss'] if classifier else ['squared_error','absolute_error','poisson','friedman_mse'])[setting])
   if control>0:kwargs.update(max_features=3,min_samples_leaf=.08,min_samples_split=.17,max_leaf_nodes=5,ccp_alpha=.005,min_weight_fraction_leaf=.03)
   if control>0 and classifier:kwargs['class_weight']='balanced'
   if control==2:kwargs['monotonic_cst']=[1,0,-1,0,0]
   cls={1:tree.DecisionTreeRegressor,2:tree.ExtraTreeRegressor,5:tree.DecisionTreeClassifier,6:tree.ExtraTreeClassifier}[kind]
   target=(yc if classifier else yr)[:,:outputs];target=target[:,0] if outputs==1 else target
   model=cls(**kwargs).fit(features,target,sample_weight=w)
   pipe=Pipeline([('tree',cls(**kwargs))]).fit(features.tocsr(),target,tree__sample_weight=w)
   np.testing.assert_array_equal(model.predict(q),pipe.predict(csr_matrix(q)))
   if not classifier:
    wrapper=TransformedTargetRegressor(regressor=cls(**kwargs)).fit(features.tocsr(),target,sample_weight=w)
    np.testing.assert_array_equal(model.predict(q),wrapper.predict(csr_matrix(q)))
   f.write(' '.join(map(str,(kind,seed,outputs,setting,control,storage)))+'\n')
   for v in [yr,yc,q,w]:emit(v)
   f.write(str(features.nnz)+'\n');emit(features.indptr+1);emit(features.indices+1);emit(features.data)
   emit(model.predict(q))
   if classifier:
    prob=model.predict_proba(q);prob=[prob] if outputs==1 else prob
    for v in prob:emit(v)
   t=model.tree_;nodes=t.node_count;f.write(str(nodes)+'\n');leaf=t.children_left<0
   state=np.column_stack([t.children_left+1,t.children_right+1,np.where(leaf,0,t.feature+1),np.where(leaf,0,t.threshold),t.impurity,t.n_node_samples,t.weighted_n_node_samples]);emit(state)
   if classifier:
    sizes=[model.n_classes_] if outputs==1 else model.n_classes_
    emit(np.column_stack([t.value[:,k,:int(n)] for k,n in enumerate(sizes)]))
   else:emit(t.value[:,:,0])
   emit(model.feature_importances_);emit(model.apply(q)+1);emit(model.decision_path(q).toarray())
   path=model.cost_complexity_pruning_path(features,target,sample_weight=w);f.write(str(len(path.ccp_alphas))+'\n');emit(path.ccp_alphas);emit(path.impurities)
 return cases

def sparse_wrapper_oracle(path):
 from sklearn.multioutput import MultiOutputRegressor,MultiOutputClassifier,RegressorChain,ClassifierChain
 from sklearn.multiclass import OneVsRestClassifier,OneVsOneClassifier,OutputCodeClassifier
 guards=[]
 try:OutputCodeClassifier(tree.DecisionTreeRegressor()).fit(np.ones((6,2)),np.arange(6)%2)
 except ValueError as e:guards.append(dict(case='output_code_regressor',exception=type(e).__name__,message=str(e)))
 assert len(guards)==1
 path.with_name('source_guards.json').write_text(json.dumps(guards,indent=2)+'\n')
 with path.open('w') as f:
  f.write('8\n')
  def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for kind in [1,2]:
   for seed in [17,18]:
    rng=np.random.RandomState(seed);x=rng.normal(size=(18,4));yr=rng.normal(size=(18,2));yc=np.column_stack([np.arange(18)%3,(np.arange(18)//2)%2])
    q=x[[0,3,6,9,12,15,17]].copy();q[0]=0;w=np.ones(18);w[:3]=0;qw=[1,2,1,0,3,1,2];target=yr[[0,3,6,9,12,15,17]];binary=(yc==1).astype(int)
    for cv in [0,3]:
     tr=(tree.DecisionTreeRegressor if kind==1 else tree.ExtraTreeRegressor)(max_depth=3,random_state=seed)
     tc=(tree.DecisionTreeClassifier if kind==1 else tree.ExtraTreeClassifier)(max_depth=3,random_state=seed)
     query=csr_matrix(q);f.write(f'{kind} {seed} {cv}\n')
     for v in [x,yr,yc,q,w]:emit(v)
     model=MultiOutputRegressor(tr).fit(csr_matrix(x),yr,sample_weight=w);emit(model.predict(query));emit(model.score(query,target,sample_weight=qw))
     model=RegressorChain(tr,order=[1,0],cv=cv or None).fit(csr_matrix(x),yr,sample_weight=w);emit(model.predict(query));emit(model.score(query,target,sample_weight=qw))
     model=MultiOutputClassifier(tc).fit(csr_matrix(x),yc,sample_weight=w);emit(model.predict(query))
     for v,classes in zip(model.predict_proba(query),model.classes_):emit(v);emit(classes)
     with sklearn.config_context(enable_metadata_routing=True):
      tc.set_fit_request(sample_weight=True)
      model=ClassifierChain(tc,order=[1,0],cv=cv or None).fit(csr_matrix(x),binary,sample_weight=w)
     emit(model.predict(query));emit(model.predict_proba(query));emit(model.score(query,binary[[0,3,6,9,12,15,17]],sample_weight=qw))
     model=OneVsRestClassifier(tc).fit(csr_matrix(x),yc[:,0]);emit(model.predict(query));emit(model.predict_proba(query))
     model=OneVsOneClassifier(tc).fit(csr_matrix(x),yc[:,0]);emit(model.predict(query));emit(model.decision_function(query))
     model=OutputCodeClassifier(tc,random_state=seed).fit(csr_matrix(x),yc[:,0]);emit(model.predict(query))
     for cls in [OneVsRestClassifier,OneVsOneClassifier]:
      model=(cls(tr,random_state=seed) if cls==OutputCodeClassifier else cls(tr)).fit(csr_matrix(x),yc[:,0]);emit(model.predict(query))
 return 8

def main():
 OUT.mkdir(exist_ok=True);os.environ.setdefault('LOKY_MAX_CPU_COUNT','1');cases=oracle(OUT/'reference.txt')
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
 if '--diagnostic' in sys.argv:
  work=Path((OUT/'diagnostic_workspace.txt').read_text());deps=Path((OUT/'prior_deps.txt').read_text())
  cmd=[str(fc),'-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
  commands=[[*cmd,'-c',str(ROOT/'src/sklearn_tree.f90'),'-o',str(work/'sklearn_tree.o')],[*cmd,str(ROOT/'test/test_sparse_tree_fit.f90'),str(work/'sklearn_tree.o'),str(deps/'dependency.a'),str(deps/'windows_locale_copy.o'),'-static-libgfortran','-Wl,--wrap=setlocale','-o',str(work/'diagnostic.exe')]]
  with (OUT/'diagnostic.log').open('w') as log:
   for c in commands:subprocess.run(c,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   for args in [[],[str(OUT/'reference.txt')]]:subprocess.run([str(work/'diagnostic.exe'),*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('Sparse tree diagnostic PASS',len(cases));return
 sparse_wrapper_oracle(OUT/'wrapper_reference.txt');final_profiles(cases)
def final_profiles(cases):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-sparse-tree-fit-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_sparse_tree_fit','test_sparse_tree_wrappers','test_sparse_tree_queries','test_tree_composition','test_pipeline_mixed','test_pipeline_matrix','test_sparse_multioutput','test_sparse_multiclass','test_sparse_chains','test_tree_pruning','test_tree_missing','test_forest_missing']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',OUT/'wrapper_reference.txt',ROOT/'validation/results/tree_composition/reference.txt']
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','pipeline.py','multioutput.py','multiclass.py','compose/_target.py']]
 result=dict(status='running',workspace=str(work),inputs=frozen,official={str(p):sha(p) for p in official},versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),cases=cases,commands=[],binaries={},profiles={})
 report=OUT/'report.json'
 def save():report.write_text(json.dumps(result,indent=2)+'\n')
 def run(cmd,**kwargs):
  cmd=list(map(str,cmd));result['commands'].append(cmd);save()
  return subprocess.run(cmd,env=env,stdin=subprocess.DEVNULL,**kwargs)
 def compact(p):
  before=sha(p);subprocess.run(['compact.exe','/C','/I','/Q',str(p)],capture_output=True,check=True);assert sha(p)==before
 def record(p):
  compact(p);result['binaries'][str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size);save()
 consumer=work/'consumer';(consumer/'app').mkdir(parents=True,exist_ok=True)
 (consumer/'app/main.f90').write_text((ROOT/'test/test_sparse_tree_fit.f90').read_text().replace('program test_sparse_tree_fit','program test_sparse_tree_fit\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-tree-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 result['consumer_sha256']=sha(consumer/'app/main.f90');result['manifest_sha256']=sha(consumer/'fpm.toml')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 save()
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'sparse tree fit native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True)
 archives=list((consumer/'build').rglob('libsparse-tree-consumer.a'));assert len(archives)==1
 artifacts=[(archives[0],'dependency.a'),*[(p,p.name) for p in (consumer/'build').rglob('*.mod')],(shim,'windows_locale_copy.o')]
 result['artifacts']={}
 for p,name in artifacts:
  target=deps/name;shutil.copy2(p,target);compact(p);compact(target);result['artifacts'][str(target)]=sha(target)
 for p in (consumer/'build').rglob('*.exe'):record(p)
 save();print('fresh fpm package PASS',flush=True)
 def profile(name):
  folder=work/name;folder.mkdir(exist_ok=True);r=dict(status='running',tests=[],guards=[],interfaces={});result['profiles'][name]=r;save()
  flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-I'+str(folder),'-I'+str(deps),'-J'+str(folder)]
  checked=['-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow'];objects=[]
  with (OUT/(name+'.log')).open('w') as log:
   for module in ['sklearn_tree','sklearn_multioutput','sklearn_multiclass','sklearn_sparse_base_dispatch','sklearn_matrix_regression','sklearn_matrix_classification']:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module
    r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_sparse_tree_fit':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_tree_composition':commands += [[exe,ROOT/'validation/results/tree_composition/reference.txt']]
    if test=='test_sparse_tree_wrappers':commands += [[exe,OUT/'wrapper_reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_sparse_tree_wrappers':
     p=run([exe,'output_code_regressor'],capture_output=True,text=True)
     r['guards'].append(dict(mode='output_code_regressor',returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
     assert p.returncode and 'output-code base requires' in p.stdout
    if test=='test_sparse_tree_fit':
     for mode,message in [('nan','finite after float32'),('infinity','finite after float32'),('overflow','finite after float32'),('weights','weights must be finite'),('width','index is out of bounds'),('empty','training must be nonempty'),('monotonic_multi','monotonic trees reject multiple outputs')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
      assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   r['status']='complete';save()
  print(name,'PASS',flush=True)
 # Sequential profiles avoid concurrent writes to shared evidence.
 try:
  profile('checked');profile('optimized')
  assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
  result['status']='complete'
 except BaseException as e:
  result['status']='failed';result['error']=repr(e);save();raise
 save();print('Sparse tree fitting PASS; 784 tree fits + 8 sparse wrapper configurations + 288 dense regression configurations per profile',flush=True)

if __name__=='__main__':main()
