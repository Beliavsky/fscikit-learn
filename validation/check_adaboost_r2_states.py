"""Pinned R2 IEEE states, stopping and NumPy weighted-median references."""
from pathlib import Path
import copy,hashlib,itertools,json,os,shutil,subprocess,sys,tempfile,warnings
from collections import Counter
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation/results/adaboost_r2_states'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def oracle(path):
 cases=list(itertools.product([3,17],range(3),range(7),range(3),range(3),[1,5],range(8)))
 notes=Counter();ieee=Counter()
 with path.open('w') as f:
  def emit(a):
   a=np.asarray(a).ravel(order='F');f.write(' '.join(format(float(v),'.17g') for v in a)+'\n')
  def check(a):
   a=np.asarray(a);ieee['nan']+=int(np.isnan(a).sum());ieee['positive_inf']+=int(np.isposinf(a).sum());ieee['negative_inf']+=int(np.isneginf(a).sum());ieee['subnormal']+=int(np.count_nonzero((a!=0)&(abs(a)<np.finfo(float).tiny)))
   f.write(str(a.size)+'\n');emit(a)
  f.write(str(len(cases))+'\n')
  for index,(seed,loss,scenario,weighted,storage,count,mode) in enumerate(cases,1):
   rng=np.random.RandomState(seed);x=rng.normal(size=(24,3));x[rng.uniform(size=x.shape)<.3]=0
   y=2+abs(rng.normal(size=24));w=(1+np.arange(24)%3).astype(float);q=rng.normal(size=(7,3));q[0]=0
   if weighted==0:w[:]=1
   elif weighted==2:w[::5]=0
   if scenario==1:x[:]=0;y=np.where(np.arange(24)%2,3.,1.)
   elif scenario==2:y[:]=4
   elif scenario==3:y[:]=1e200
   elif scenario==4:y=np.where(np.arange(24)%2,1e308,-1e308)
   elif scenario==5:y[:]=1e308
   elif scenario==6:y*=1e150
   features=x if storage==0 else csr_matrix(x)
   if storage==2:features=features.tocsc()
   options=dict(estimator=DecisionTreeRegressor(max_depth=3),random_state=seed,loss=['linear','square','exponential'][loss])
   weight=w if weighted else None
   with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    if mode<5:rate=[.7,np.nextafter(0.,1.),1e-300,1e308,np.finfo(float).max][mode]
    else:
     unit=AdaBoostRegressor(n_estimators=1,learning_rate=1.,**options).fit(features,y,sample_weight=weight)
     alpha=unit.estimator_weights_[0];critical=np.finfo(float).max
     if np.isfinite(alpha) and alpha>1:critical=critical/alpha
     if mode==5:rate=np.nextafter(critical,0.)
     elif mode==6:rate=critical
     else:rate=np.nextafter(critical,np.inf) if critical<np.finfo(float).max else critical
    model=AdaBoostRegressor(n_estimators=count,learning_rate=rate,**options).fit(features,y,sample_weight=weight)
    f.write(' '.join(map(str,[seed,loss,scenario,weighted,storage,count,format(rate,'.17g')]))+'\n')
    for a in [x,y,w,q]:emit(a)
    check([len(model.estimators_),model.n_features_in_]);check(model.estimator_weights_);check(model.estimator_errors_);check(model.feature_importances_)
    check(model.predict(q));check(model.predict(csr_matrix(q)))
    check(np.array(list(model.staged_predict(q))).T);check(np.array(list(model.staged_predict(csr_matrix(q)))).T)
    for estimator in model.estimators_:
     t=estimator.tree_;check([t.node_count,t.max_depth,estimator.random_state])
     check(np.column_stack([t.children_left+1,t.children_right+1,np.where(t.children_left>=0,t.feature+1,-1),np.where(t.children_left>=0,t.threshold,0),t.impurity,t.weighted_n_node_samples,t.n_node_samples,t.value[:,0,0]]))
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
   if index%500==0:print('R2 fitted oracle',index,'/',len(cases),flush=True)
  manual=manual_oracle(f,emit,check,notes)
 summary=dict(fitted_cases=len(cases),manual_cases=manual,ieee_values=dict(ieee),warnings=dict(notes))
 (OUT/'source_summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

def manual_oracle(f,emit,check,notes):
 x=np.arange(4,dtype=float)[:,None];template=DecisionTreeRegressor(max_depth=2,random_state=0).fit(x,x[:,0]);leaves=template.apply(x)
 model=AdaBoostRegressor(n_estimators=1,random_state=3).fit(x,x[:,0])
 cases=list(itertools.product([1,2,3,8,9,16,17,32,33,64,65,129,257],range(7),range(4)))
 f.write(str(len(cases))+'\n')
 for n,weight_mode,value_mode in cases:
  weights=np.ones(n);j=np.arange(n)
  if weight_mode==1:weights[:]=0
  elif weight_mode==2:weights[:]=1e308;weights[::3]=1
  elif weight_mode==3:weights[::2]=np.inf
  elif weight_mode==4:weights[n//2]=np.nan
  elif weight_mode==5:weights[:]=np.nextafter(0.,1.);weights[::3]=0
  elif weight_mode==6:weights[:]=0;weights[-1]=1
  values=np.array([j+i/4 for i in range(4)],dtype=float)
  if value_mode==1:values=np.array([(j+i)%4 for i in range(4)],dtype=float)
  elif value_mode==2:values=np.array([np.array([-np.inf,0.,np.inf,np.nan])[(j+i)%4] for i in range(4)])
  elif value_mode==3:values=np.array([np.where((j+i)%2,-0.,0.) for i in range(4)])
  model.estimator_weights_=weights;model.estimators_=[]
  for k in range(n):
   child=copy.deepcopy(template);child.tree_.value[leaves,0,0]=values[:,k];model.estimators_.append(child)
  f.write(str(n)+'\n');emit(weights);emit(values)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always');check(model.predict(x));check(model.predict(csr_matrix(x)));check(np.array(list(model.staged_predict(x))).T);check(np.array(list(model.staged_predict(csr_matrix(x)))).T)
  notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
 return len(cases)

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt')
 from reference_ieee_products import oracle as product_oracle
 product_oracle(OUT/'products');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-r2-states-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_adaboost_r2_states','test_ieee_product_boundaries','test_sparse_adaboost','test_adaboost_regression','test_adaboost_tree_controls','test_adaboost_composition']
 modules=['sklearn_ieee_math','sklearn_adaboost_regression']
 product=json.loads((OUT/'products/source_summary.json').read_text())
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',ROOT/'validation/results/sparse_adaboost/reference.txt',OUT/'source_summary.json',OUT/'products/reference.txt',OUT/'products/source_summary.json',Path(product['binary'])]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','multioutput.py','multiclass.py','pipeline.py']]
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_adaboost_r2_states.f90').read_text().replace('program test_adaboost_r2_states','program test_adaboost_r2_states\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="r2-states-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'AdaBoost R2 state native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libr2-states-consumer.a'));assert len(archives)==1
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
    if test=='test_adaboost_r2_states':commands += [[exe,OUT/'reference.txt']]
    if test=='test_ieee_product_boundaries':commands += [[exe,OUT/'products/reference.txt']]
    if test=='test_sparse_adaboost':commands += [[exe,ROOT/'validation/results/sparse_adaboost/reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
   exe=folder/'reference_adaboost_regression_driver.exe'
   run([fc,*flags,*checked,ROOT/'app/reference_adaboost_regression_driver.f90',*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
   dense_report=OUT/('dense_'+name+'.json')
   cmd=[sys.executable,ROOT/'validation/compare_adaboost_regression.py','--executable',exe,'--report',dense_report]
   p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
   r['dense_report_sha256']=sha(dense_report)
   exe=folder/'reference_ada_tree_controls_driver.exe'
   run([fc,*flags,*checked,ROOT/'app/reference_ada_tree_controls_driver.f90',*objects,deps/'dependency.a',deps/'windows_locale_copy.o','-static-libgfortran','-Wl,--wrap=setlocale','-o',exe],stdout=log,stderr=subprocess.STDOUT,check=True);record(exe)
   control_report=OUT/('controls_'+name+'.json')
   cmd=[sys.executable,ROOT/'validation/compare_ada_tree_controls.py','--kind','regression','--executable',exe,'--report',control_report]
   p=run(cmd,cwd=ROOT,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
   r['control_report_sha256']=sha(control_report)
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('AdaBoost R2 state final PASS',flush=True)

if __name__=='__main__':main()
