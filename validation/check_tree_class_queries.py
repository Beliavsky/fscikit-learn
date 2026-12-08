"""Tree classifier label validation and direct log-probability references."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,shutil,warnings,collections
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.tree import DecisionTreeClassifier,ExtraTreeClassifier
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/tree_class_queries'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def oracle(path):
 cases=[];notes=collections.Counter()
 for kind in [1,2]:
  for seed in [7,17]:
   for outputs in [1,2,3]:
    for storage in [0,1,2]:
     for criterion in range(3):
      for weightmode in (range(5) if storage==0 else range(4)):cases.append((kind,seed,outputs,storage,criterion,weightmode))
 with path.open('w') as f:
  f.write(str(len(cases))+'\n')
  def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  for kind,seed,outputs,storage,criterion,weightmode in cases:
   rng=np.random.RandomState(seed);x=rng.normal(size=(12,3));x[rng.uniform(size=x.shape)<.3]=0
   y=np.column_stack([np.arange(12)%3,np.arange(12)%2,np.arange(12)%4]);w=(1+np.arange(12)%3).astype(float)
   if weightmode==1:w[:]=0
   elif weightmode in [2,3]:w[:]=0;w[0]=-1;w[1]=2 if weightmode==2 else 1
   elif weightmode==4:x[[0,3,6],0]=np.nan;x[[1,4],1]=np.nan
   target=y[:,0] if outputs==1 else y[:,:outputs]
   features=x if storage==0 else csr_matrix(x)
   if storage==2:features=features.tocsc()
   cls=DecisionTreeClassifier if kind==1 else ExtraTreeClassifier
   model=cls(random_state=seed,max_depth=3,criterion=['gini','entropy','log_loss'][criterion]).fit(features,target,sample_weight=w)
   f.write(' '.join(map(str,(kind,seed,outputs,storage,criterion,weightmode,7)))+'\n');emit(x);emit(y);emit(w)
   base=rng.normal(size=(6,3));base[0]=0
   for querymode in range(7):
    checked=querymode in [0,1,6];n=0 if querymode in [4,5] else 6;q=base[:n].copy()
    if querymode in [2,3]:q[0,0]=np.nan;q[1,1]=np.inf;q[2,2]=-np.inf
    if querymode==6:q[0,0]=np.nan;q[1,1]=np.nan
    if querymode%2:
     ptr=[0];idx=[];data=[]
     for row in q:
      idx.extend([2,1,0,2,1,0]);data.extend([99.,99.,99.,row[2],row[1],row[0]]);ptr.append(len(idx))
     query=csr_matrix((np.array(data,dtype=np.float64 if checked else np.float32),np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=(n,3))
    else:query=q if checked else q.astype(np.float32)
    f.write(f'{querymode} {n} {int(checked)}\n')
    if querymode%2:
     f.write(str(query.nnz)+'\n');emit(query.indptr+1);emit(query.indices+1);emit(query.data)
    else:emit(query)
    with warnings.catch_warnings(record=True) as caught:
     warnings.simplefilter('always');labels=model.predict(query,check_input=checked);emit(labels)
     if outputs==1:emit(labels)
     prob=model.predict_proba(query,check_input=checked)
     logs=model.predict_log_proba(query) if checked else None
     if outputs==1:
      if checked:emit(logs)
      prob=[prob];logs=[logs] if checked else None
     for k in range(outputs):
      emit(prob[k])
      if checked:emit(logs[k])
    notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
 (OUT/'source_summary.json').write_text(json.dumps(dict(cases=len(cases),queries=len(cases)*7,warnings=dict(notes)),indent=2)+'\n')
 return cases

def main():
 OUT.mkdir(exist_ok=True);cases=oracle(OUT/'reference.txt');final_profiles(cases)
def final_profiles(cases):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-tree-class-query-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_tree_class_queries','test_sparse_forest_fit','test_sparse_tree_fit','test_tree_composition','test_tree_missing','test_tree_class_weight','test_joint_trees','test_joint_class_forests','test_sparse_multiclass','test_sparse_multioutput','test_classifier_chain','test_tree_embedding_missing']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_forest_fit/reference.txt',ROOT/'validation/results/sparse_tree_fit/reference.txt',ROOT/'validation/results/tree_composition/reference.txt']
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_tree_class_queries.f90').read_text().replace('program test_tree_class_queries','program test_tree_class_queries\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="tree-class-query-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 result['consumer_sha256']=sha(consumer/'app/main.f90');result['manifest_sha256']=sha(consumer/'fpm.toml')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 save()
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'tree classifier query native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True)
 archives=list((consumer/'build').rglob('libtree-class-query-consumer.a'));assert len(archives)==1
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
   for module in ['sklearn_tree']:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module
    r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_tree_class_queries':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_sparse_forest_fit':commands += [[exe,ROOT/'validation/results/sparse_forest_fit/reference.txt']]
    if test=='test_sparse_tree_fit':commands += [[exe,ROOT/'validation/results/sparse_tree_fit/reference.txt']]
    if test=='test_tree_composition':commands += [[exe,ROOT/'validation/results/tree_composition/reference.txt'],[exe,'forest_sparse_fit']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_tree_class_queries':
     for mode,message in [('unfitted','not fitted'),('sparse_nan','finite after float32'),('empty_log','feature shape mismatch'),('width','feature shape mismatch')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
      assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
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
 save();print('Tree class queries PASS; new class-query references and retained forest/tree/dense regressions',flush=True)




if __name__=='__main__':main()
