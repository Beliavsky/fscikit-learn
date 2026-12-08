"""Reference and fresh-package validation of CSR tree/forest query methods."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,shutil,subprocess,sys,tempfile
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn import tree,ensemble

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/tree_composition'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
from check_sparse_tree_queries import oracle

def wrapper_oracle(path):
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
     model=MultiOutputRegressor(tr).fit(x,yr,sample_weight=w);emit(model.predict(query));emit(model.score(query,target,sample_weight=qw))
     model=RegressorChain(tr,order=[1,0],cv=cv or None).fit(x,yr,sample_weight=w);emit(model.predict(query));emit(model.score(query,target,sample_weight=qw))
     model=MultiOutputClassifier(tc).fit(x,yc,sample_weight=w);emit(model.predict(query))
     for v,classes in zip(model.predict_proba(query),model.classes_):emit(v);emit(classes)
     with sklearn.config_context(enable_metadata_routing=True):
      tc.set_fit_request(sample_weight=True)
      model=ClassifierChain(tc,order=[1,0],cv=cv or None).fit(x,binary,sample_weight=w)
     emit(model.predict(query));emit(model.predict_proba(query));emit(model.score(query,binary[[0,3,6,9,12,15,17]],sample_weight=qw))
     model=OneVsRestClassifier(tc).fit(x,yc[:,0]);emit(model.predict(query));emit(model.predict_proba(query))
     model=OneVsOneClassifier(tc).fit(x,yc[:,0]);emit(model.predict(query));emit(model.decision_function(query))
     model=OutputCodeClassifier(tc,random_state=seed).fit(x,yc[:,0]);emit(model.predict(query))
     for cls in [OneVsRestClassifier,OneVsOneClassifier]:
      model=(cls(tr,random_state=seed) if cls==OutputCodeClassifier else cls(tr)).fit(x,yc[:,0]);emit(model.predict(query))
 return 8

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
 cases=oracle(OUT/'reference.txt');wrapper_oracle(OUT/'wrapper_reference.txt')
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-tree-compose-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_tree_composition','test_tree_wrappers','test_pipeline_mixed','test_pipeline_matrix','test_sparse_multioutput','test_sparse_multiclass','test_sparse_chains','test_regressor_chain','test_classifier_chain','test_target_joint']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',OUT/'wrapper_reference.txt']
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['tree/_tree.pyx','tree/_classes.py','ensemble/_forest.py']]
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_tree_composition.f90').read_text().replace('program test_tree_composition','program test_tree_composition\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-tree-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 result['consumer_sha256']=sha(consumer/'app/main.f90');result['manifest_sha256']=sha(consumer/'fpm.toml')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 save()
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'tree composition queries passed' in (OUT/'package.log').read_text()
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
   for module in ['sklearn_multioutput','sklearn_multiclass','sklearn_sparse_base_dispatch','sklearn_matrix_classification']:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module
    r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_tree_composition':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_tree_wrappers':commands += [[exe,OUT/'wrapper_reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_tree_wrappers':
     p=run([exe,'output_code_regressor'],capture_output=True,text=True)
     r['guards'].append(dict(mode='output_code_regressor',returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
     assert p.returncode and 'output-code base requires' in p.stdout
    if test=='test_tree_composition':
     for mode,message in [('forest_sparse_fit','no native CSR fit bridge'),('forest_nan','finite after float32'),('duplicate_overflow','finite after float32'),('nan','finite after float32'),('infinity','finite after float32'),('overflow','finite after float32'),('width','feature shape mismatch'),('empty','feature shape mismatch')]:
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
 save();print('Tree composition validation PASS; 288 pipeline configurations + 8 wrapper configurations per profile',flush=True)
if __name__=='__main__':main()
