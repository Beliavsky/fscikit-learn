"""Reference and fresh-package validation of CSR tree/forest query methods."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,shutil,subprocess,sys,tempfile
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn import tree,ensemble

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/sparse_tree_queries'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def oracle(path):
    classes=[tree.DecisionTreeRegressor,tree.ExtraTreeRegressor,ensemble.RandomForestRegressor,ensemble.ExtraTreesRegressor,
             tree.DecisionTreeClassifier,tree.ExtraTreeClassifier,ensemble.RandomForestClassifier,ensemble.ExtraTreesClassifier]
    cases=[]
    with path.open('w') as f:
        f.write('288\n')
        def emit(a):f.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
        for seed in [17,18]:
          rng=np.random.RandomState(seed);x=rng.normal(size=(18,4));x[::4,1]=0
          yr=1+rng.uniform(0,8,(18,2));yc=np.column_stack([np.arange(18)%3,(np.arange(18)//2)%2])
          q=x[[0,3,6,9,12,15,17]].copy();q[0]=0
          w=np.ones(18);w[:3]=0;qw=[1,2,1,0,3,1,2]
          for outputs in [1,2]:
           yc[:,0]=np.arange(18)%(3 if outputs==1 else 2)
           for setting in range(3):
            for mode in range(3):
             ptr=[0];idx=[];data=[]
             for row in q:
              cols=range(4) if mode<2 else range(3,-1,-1)
              if mode==2:
               idx.extend(cols);data.extend([99]*4)
              for j in cols:
               if mode!=0 or row[j]!=0:idx.append(j);data.append(row[j])
              ptr.append(len(idx))
             sparse=csr_matrix((np.array(data),np.array(idx,dtype=np.int32),np.array(ptr,dtype=np.int32)),shape=q.shape)
             for kind,cls in enumerate(classes,1):
              classifier=kind>4;forest=kind in [3,4,7,8]
              kwargs=dict(max_depth=3,random_state=seed,max_features=4,criterion=(['gini','entropy','log_loss'] if classifier else ['squared_error','absolute_error','poisson'])[setting])
              if forest:kwargs.update(n_estimators=3,bootstrap=False)
              model=cls(**kwargs);y=(yc if classifier else yr)[:,:outputs];model.fit(x,y[:,0] if outputs==1 else y,sample_weight=w)
              f.write(f'{kind} {outputs} {seed} {setting} {mode}\n')
              for a in [x,yr,yc,q+99 if mode==2 else q,w]:emit(a)
              f.write(str(len(data))+'\n');emit(np.array(ptr)+1);emit(np.array(idx)+1);emit(data)
              pred=model.predict(sparse);pred=pred.reshape(7,outputs)
              emit(pred)
              if classifier:
               prob=model.predict_proba(sparse);prob=[prob] if outputs==1 else prob
               for a in prob:emit(a)
               if forest:
                with np.errstate(divide='ignore'):logs=model.predict_log_proba(sparse)
                logs=[logs] if outputs==1 else logs
                for a in logs:emit(np.exp(a))
               if outputs==1:
                emit(pred);emit(prob[0])
                if forest:emit(np.exp(logs[0]))
              else:
               emit(pred) # matrix bridge
               if outputs==1:emit(pred)
              emit(model.apply(sparse)+1)
              paths=model.decision_path(sparse)
              if forest:paths,offset=paths
              emit(paths.toarray())
              if forest:emit(offset)
              yy=y[[0,3,6,9,12,15,17]]
              emit(model.score(sparse,yy[:,0] if outputs==1 else yy,sample_weight=qw))
              cases.append(dict(kind=kind,outputs=outputs,seed=seed,setting=setting,storage=mode))
    return cases

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 cases=oracle(OUT/'reference.txt')
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-sparse-tree-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_sparse_tree_queries','test_target_joint','test_target_joint_search','test_joint_trees','test_joint_forests','test_joint_class_forests','test_tree_missing','test_forest_missing','test_tree_paths']
 tests=[n for n in tests if (ROOT/'test'/(n+'.f90')).exists()]
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt']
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_sparse_tree_queries.f90').read_text().replace('program test_sparse_tree_queries','program test_sparse_tree_queries\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="sparse-tree-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 result['consumer_sha256']=sha(consumer/'app/main.f90');result['manifest_sha256']=sha(consumer/'fpm.toml')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 save()
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'sparse tree queries passed' in (OUT/'package.log').read_text()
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
   for module in ['sklearn_tree','sklearn_ensemble','sklearn_matrix_regression']:
    obj=folder/(module+'.o');run([fc,*flags,*(['-O3'] if name=='optimized' else checked),'-c',ROOT/'src'/(module+'.f90'),'-o',obj],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert sha(folder/(module+'.mod'))==sha(deps/(module+'.mod')),module
    r['interfaces'][module]=sha(folder/(module+'.mod'));objects.append(obj)
   for test in tests:
    exe=folder/(test+'.exe');run([fc,*flags,*checked,ROOT/'test'/(test+'.f90'),*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
    commands=[[exe]]
    if test=='test_sparse_tree_queries':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_sparse_tree_queries':
     for mode,message in [('forest_nan','finite after float32'),('duplicate_overflow','finite after float32'),('nan','finite after float32'),('infinity','finite after float32'),('overflow','finite after float32'),('width','feature shape mismatch'),('empty','feature shape mismatch')]:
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
 save();print('CSR tree reference validation PASS; 288 Source cases per profile',flush=True)
if __name__=='__main__':main()
