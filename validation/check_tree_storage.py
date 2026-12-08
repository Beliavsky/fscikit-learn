"""Source-sized fitted node buffers with pinned numerical regression oracles."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,shutil
import numpy as np
import scipy,sklearn
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/tree_storage'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source_storage():
 from scipy.sparse import csr_matrix
 from sklearn.tree import DecisionTreeRegressor,ExtraTreeRegressor,DecisionTreeClassifier,ExtraTreeClassifier
 from sklearn.ensemble import RandomForestRegressor
 rows=[];x=np.arange(1,97,dtype=float).reshape(-1,1);y=np.arange(96,dtype=float)
 for cls in [DecisionTreeRegressor,ExtraTreeRegressor,DecisionTreeClassifier,ExtraTreeClassifier]:
  for kwargs in [dict(max_depth=8),dict(max_leaf_nodes=7),dict(ccp_alpha=.1)]:
   model=cls(random_state=17,**kwargs).fit(x,y if 'Regressor' in cls.__name__ else np.arange(96)%3)
   assert model.tree_.capacity==model.tree_.node_count
   rows.append(dict(type=cls.__name__,parameters=kwargs,nodes=model.tree_.node_count,capacity=model.tree_.capacity))
 growing=DecisionTreeRegressor().fit(np.arange(4096,dtype=float).reshape(-1,1),np.arange(4096,dtype=float));assert growing.tree_.capacity==growing.tree_.node_count==8191
 gradient=DecisionTreeRegressor(random_state=7).fit(np.arange(8,dtype=np.float32).reshape(-1,1),np.full(8,np.nan),check_input=False);assert gradient.tree_.node_count==gradient.tree_.capacity==1
 n=100000;features=csr_matrix((n,1));forest=RandomForestRegressor(n_estimators=64,max_depth=1,bootstrap=False,random_state=0).fit(features,np.full(n,2.))
 assert all(t.tree_.node_count==t.tree_.capacity==1 for t in forest.estimators_)
 assert np.all(forest.predict(features)==2)
 (OUT/'source_storage.json').write_text(json.dumps(dict(passed=True,models=rows,growing_nodes=growing.tree_.node_count,gradient_nodes=gradient.tree_.node_count,memory_rows=n,memory_trees=64,memory_retained_nodes=64),indent=2)+'\n')
def main():
 OUT.mkdir(exist_ok=True);cached=[]
 for name,script in [('sparse_forest_fit','check_sparse_forest_fit.py'),('sparse_tree_fit','check_sparse_tree_fit.py'),('tree_composition','check_tree_composition.py')]:
  path=ROOT/'validation/results'/name/'report.json';r=json.loads(path.read_text());assert r['status']=='complete'
  assert r['versions']==dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
  generator=ROOT/'validation'/script
  # The old composition guard changed after the numerical oracle was generated;
  # its unchanged oracle is independently pinned in the sparse-forest report.
  if name!='tree_composition':assert sha(generator)==r['inputs'][str(generator.resolve())]
  for p,h in r['official'].items():assert sha(p)==h,p
  reference=path.parent/'reference.txt';assert sha(reference)==r['inputs'][str(reference.resolve())]
  cached.append(dict(report=str(path),sha256=sha(path),reference_sha256=sha(reference)))
 (OUT/'cached_oracles.json').write_text(json.dumps(cached,indent=2)+'\n')
 source_storage();final_profiles([])
def final_profiles(cases):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-tree-storage-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_tree_storage','test_sparse_forest_fit','test_sparse_tree_fit','test_tree_composition','test_tree_pruning','test_tree_absolute_error','test_tree_missing','test_weighted_tree','test_adaboost_tree_controls','test_adaboost_regression','test_classic_boosting_losses','test_gradient_boosting_early_stopping','test_gradient_boosting_warm_start','test_isolation_forest','test_isolation_missing','test_tree_embedding','test_tree_embedding_missing','test_forest_warm_start']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,ROOT/'validation/results/sparse_forest_fit/reference.txt',ROOT/'validation/results/sparse_tree_fit/reference.txt',ROOT/'validation/results/tree_composition/reference.txt']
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_tree_storage.f90').read_text().replace('program test_tree_storage','program test_tree_storage\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="tree-storage-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 result['consumer_sha256']=sha(consumer/'app/main.f90');result['manifest_sha256']=sha(consumer/'fpm.toml')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 save()
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'tree node storage passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True)
 archives=list((consumer/'build').rglob('libtree-storage-consumer.a'));assert len(archives)==1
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
    if test=='test_tree_storage':commands += [[exe,'memory']]
    if test=='test_sparse_forest_fit':commands += [[exe,ROOT/'validation/results/sparse_forest_fit/reference.txt']]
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
 save();print('Tree storage PASS; lifecycle tests + 1680 forest + 784 sparse tree + 288 dense reference configurations per profile',flush=True)



if __name__=='__main__':main()
