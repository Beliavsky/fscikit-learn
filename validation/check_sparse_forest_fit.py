"""Sparse RandomForest/ExtraTrees fitting and OOB reference validation."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,shutil,warnings,collections
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn import ensemble
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/sparse_forest_fit'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def oracle(path):
 cases=[];notes=collections.Counter();snapshots=0
 for kind in [1,2,5,6]:
  for seed in [17,18]:
   for outputs in [1,2]:
    for setting in range(4 if kind<=2 else 3):
     for control in ([0,1,2] if outputs==1 else [0,1]):
      for boot in range(3):
       for storage in range(4):cases.append((kind,seed,outputs,setting,control,boot,storage))
 with path.open('w') as f:
  f.write(str(len(cases))+'\n')
  def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for kind,seed,outputs,setting,control,boot,storage in cases:
   rng=np.random.RandomState(seed);x=rng.normal(size=(24,5));x[rng.uniform(size=x.shape)<.7]=0;yr=1+rng.uniform(0,5,(24,2));yc=np.column_stack([np.arange(24)%3,(np.arange(24)//2)%2])
   if boot==1 or control==2:yc[:,0]=np.arange(24)%2
   q=x[[0,2,5,8,11,14,17,20,23]].copy();q[0]=0;w=(1+np.arange(24)%3).astype(float);w[::7]=0
   ptr=[0];idx=[];data=[]
   for row in x:
    for j in (range(5) if storage==0 else range(4,-1,-1)):
     if storage==0 and row[j]==0:continue
     if storage>=2:idx.extend([j,j]);data.extend([.25*row[j],.75*row[j]])
     else:idx.append(j);data.append(row[j])
    ptr.append(len(idx))
   features=csr_matrix((data,np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=x.shape)
   if storage==3:
    features=features.tocsc()
    for j in range(5):
     first,last=features.indptr[j:j+2];features.indices[first:last]=features.indices[first:last][::-1];features.data[first:last]=features.data[first:last][::-1]
   classifier=kind>2;counts=[2,5,5,6] if seed==17 and setting==0 and control==1 and storage in [0,3] else [5]
   kwargs=dict(n_estimators=counts[0],max_depth=4,random_state=seed,warm_start=len(counts)>1,criterion=(['gini','entropy','log_loss'] if classifier else ['squared_error','absolute_error','poisson','friedman_mse'])[setting])
   if boot==1:kwargs.update(bootstrap=True,max_samples=.75,oob_score=True)
   elif boot==2:kwargs['bootstrap']=False
   if control>0:kwargs.update(max_features=3,min_samples_leaf=.08,min_samples_split=.17,max_leaf_nodes=5,ccp_alpha=.005,min_weight_fraction_leaf=.03)
   if control>0 and classifier:kwargs['class_weight']='balanced_subsample' if boot==1 else 'balanced'
   if control==2:kwargs['monotonic_cst']=[1,0,-1,0,0]
   cls={1:ensemble.RandomForestRegressor,2:ensemble.ExtraTreesRegressor,5:ensemble.RandomForestClassifier,6:ensemble.ExtraTreesClassifier}[kind];model=cls(**kwargs)
   y=(yc if classifier else yr)[:,:outputs];y=y[:,0] if outputs==1 else y
   f.write(' '.join(map(str,(kind,seed,outputs,setting,control,boot,storage,len(counts))))+'\n')
   for a in [yr,yc,q,w]:emit(a)
   f.write(str(features.nnz)+'\n');emit(features.indptr+1);emit(features.indices+1);emit(features.data)
   for nt in counts:
    f.write(str(nt)+'\n');model.set_params(n_estimators=nt)
    with warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always');model.fit(features,y,sample_weight=w)
     if nt==counts[-1]:
      pipe=Pipeline([('forest',clone(model))]).fit(features.tocsr(),y,forest__sample_weight=w)
      np.testing.assert_array_equal(model.predict(csr_matrix(q)),pipe.predict(csr_matrix(q)))
      if not classifier:
       wrapped=TransformedTargetRegressor(regressor=clone(model)).fit(features.tocsr(),y,sample_weight=w)
       np.testing.assert_array_equal(model.predict(csr_matrix(q)),wrapped.predict(csr_matrix(q)))
     emit(model.predict(csr_matrix(q)))
     if classifier:
      prob=model.predict_proba(csr_matrix(q));prob=[prob] if outputs==1 else prob
      for a in prob:emit(a)
     emit(model.feature_importances_);emit(model.apply(csr_matrix(q))+1)
     path,offset=model.decision_path(csr_matrix(q));emit(path.toarray());emit(offset)
     samples=np.column_stack(model.estimators_samples_);emit(samples+1)
     if boot==1:
      oob=np.sum(np.column_stack([np.bincount(v,minlength=24)==0 for v in model.estimators_samples_]),axis=1);emit(oob)
      if classifier:
       a=model.oob_decision_function_
       if outputs==1:emit(a)
       else:
        for k in range(outputs):emit(a[:,:,k])
      else:emit(model.oob_prediction_)
      emit(model.oob_score_)
     for component in model.estimators_:
      emit(component.random_state);t=component.tree_;f.write(str(t.node_count)+'\n');leaf=t.children_left<0
      emit(np.column_stack([t.children_left+1,t.children_right+1,np.where(leaf,0,t.feature+1),np.where(leaf,0,t.threshold),t.impurity,t.n_node_samples,t.weighted_n_node_samples]))
      if classifier:
       sizes=[component.n_classes_] if outputs==1 else component.n_classes_;emit(np.column_stack([t.value[:,k,:int(n)] for k,n in enumerate(sizes)]))
      else:emit(t.value[:,:,0])
    notes.update(type(v.message).__name__+': '+str(v.message) for v in caught);snapshots+=1
 (OUT/'source_summary.json').write_text(json.dumps(dict(cases=len(cases),snapshots=snapshots,warnings=dict(notes),versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__)),indent=2)+'\n')
 return cases

def main():
 OUT.mkdir(exist_ok=True);cases=oracle(OUT/'reference.txt')
 if '--diagnostic' in sys.argv:
  work=Path((OUT/'diagnostic_workspace.txt').read_text());deps=Path((OUT/'prior_deps.txt').read_text());fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe')
  env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH']);flags=['-pipe','-ffree-line-length-none','-fimplicit-none','-Werror=implicit-interface','-ffree-form','-fcheck=all','-fbacktrace','-ffpe-trap=invalid,zero,overflow','-I'+str(work),'-I'+str(deps),'-J'+str(work)]
  with (OUT/'diagnostic.log').open('w') as log:
   for module in ['sklearn_tree','sklearn_ensemble']:subprocess.run([fc,*flags,'-c',ROOT/'src'/(module+'.f90'),'-o',work/(module+'.o')],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   subprocess.run([fc,*flags,ROOT/'test/test_sparse_forest_fit.f90',work/'sklearn_tree.o',work/'sklearn_ensemble.o',deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',work/'diagnostic.exe'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
   for args in [[],[OUT/'reference.txt']]:subprocess.run([work/'diagnostic.exe',*args],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  print('Sparse forest diagnostic PASS',len(cases));return
 final_profiles(cases)
def final_profiles(cases):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-sparse-forest-fit-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_sparse_forest_fit','test_sparse_tree_fit','test_tree_composition','test_pipeline_mixed','test_pipeline_matrix','test_regression_forests','test_classification_forests','test_joint_forests','test_joint_class_forests','test_forest_warm_start','test_forest_missing','test_forest_monotonic','test_forest_fractional_samples']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_tree_fit/reference.txt',ROOT/'validation/results/tree_composition/reference.txt']
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','ensemble/_forest.py','pipeline.py','multioutput.py','multiclass.py','compose/_target.py']]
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_sparse_forest_fit.f90').read_text().replace('program test_sparse_forest_fit','program test_sparse_forest_fit\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-forest-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 result['consumer_sha256']=sha(consumer/'app/main.f90');result['manifest_sha256']=sha(consumer/'fpm.toml')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 save()
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'sparse forest fit native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True)
 archives=list((consumer/'build').rglob('libsparse-forest-consumer.a'));assert len(archives)==1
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
   for module in ['sklearn_tree','sklearn_ensemble','sklearn_sparse_base_dispatch','sklearn_matrix_regression','sklearn_matrix_classification']:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module
    r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_sparse_forest_fit':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_sparse_tree_fit':commands += [[exe,ROOT/'validation/results/sparse_tree_fit/reference.txt']]
    if test=='test_tree_composition':commands += [[exe,ROOT/'validation/results/tree_composition/reference.txt'],[exe,'forest_sparse_fit']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_sparse_forest_fit':
     for mode,message in [('nan','finite after float32'),('weights','weights must be finite'),('oob_without_bootstrap','OOB scoring requires bootstrap'),('max_samples','max_samples fraction'),('monotonic_multi','monotonic trees reject multiple outputs')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
      assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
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
 save();print('Sparse forest fitting PASS; 1680 forest configurations + 784 sparse tree + 288 dense regression configurations per profile',flush=True)


if __name__=='__main__':main()
