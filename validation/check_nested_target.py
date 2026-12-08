"""Direct nested target wrappers and delegated signed weights versus sklearn 1.6.1."""
from pathlib import Path
import hashlib,io,itertools,json,os,shutil,subprocess,sys,tempfile,warnings
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import MaxAbsScaler,StandardScaler,FunctionTransformer
from sklearn.linear_model import Ridge,ElasticNet,MultiTaskElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.dummy import DummyRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor,BaggingRegressor,RandomForestRegressor
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'validation/results/nested_target'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def expand(a):return np.column_stack([a,2*a+1])
def unexpand(a):return a[:,:a.shape[1]//2]
def reduce(a):return a.sum(axis=1,keepdims=True)
def unreduce(a):return np.repeat(a/3,3,axis=1)
def target_transform(kind):
 if kind==0:return StandardScaler()
 if kind==1:return FunctionTransformer(lambda a:np.log(1+a),lambda a:np.exp(a)-1)
 if kind==2:return FunctionTransformer(expand,unexpand)
 return FunctionTransformer(reduce,unreduce,check_inverse=False)
def leaf(code,seed):
 return [Ridge(alpha=.7,solver='lsqr',tol=1e-12),DecisionTreeRegressor(max_depth=3,random_state=seed),
 ElasticNet(alpha=.03,l1_ratio=.4,max_iter=10000,tol=1e-10,warm_start=True),DummyRegressor(),
 KNeighborsRegressor(n_neighbors=1,algorithm='brute'),MultiTaskElasticNet(alpha=.03,l1_ratio=.4,max_iter=10000,tol=1e-10,warm_start=True),
 GradientBoostingRegressor(n_estimators=3,max_depth=2,learning_rate=.13,random_state=seed,warm_start=True),
 BaggingRegressor(estimator=DecisionTreeRegressor(max_depth=2),n_estimators=3,random_state=seed,warm_start=True),
 RandomForestRegressor(n_estimators=3,max_depth=3,random_state=seed,warm_start=True)][code]
def pipeline(base,kind):
 encode=FunctionTransformer(csr_matrix,accept_sparse=True,feature_names_out='one-to-one')
 if kind==3:base=TransformedTargetRegressor(regressor=pipeline(base,0),transformer=StandardScaler())
 if kind==4:base=pipeline(base,0)
 if kind==2:return Pipeline([('prefix',Pipeline([('encode',encode),('scale',MaxAbsScaler())])),('leaf',base)])
 if kind==1:return Pipeline([('encode',encode),('scale',MaxAbsScaler()),('leaf',base)])
 return Pipeline([('scale',MaxAbsScaler()),('leaf',base)])
def regressor(base,kind):
 def target(child):return TransformedTargetRegressor(regressor=child,transformer=StandardScaler())
 if kind==0:return target(base)
 if kind==1:return target(target(base))
 if kind==2:return target(pipeline(base,0))
 if kind==3:return pipeline(target(target(base)),0)
 return target(target(pipeline(base,1)))
def inspect(model,response,check):
 if isinstance(model,TransformedTargetRegressor):
  original=np.asarray(response);matrix=original.reshape(-1,1) if original.ndim==1 else original
  transformed=model.transformer_.transform(matrix);columns=transformed.shape[1]
  check([model._training_dim,matrix.shape[1],columns,model.n_features_in_])
  inspect(model.regressor_,transformed.ravel() if columns==1 else transformed,check)
 elif isinstance(model,Pipeline):
  check([model.n_features_in_,np.ndim(response)])
  inspect(model.steps[-1][1],response,check)
def weight_path(model):
 if isinstance(model,Pipeline):return model.steps[-1][0]+'__'+weight_path(model.steps[-1][1])
 if isinstance(model,TransformedTargetRegressor):return weight_path(model.regressor)
 return 'sample_weight'
def oracle(path):
 assert (sklearn.__version__,np.__version__,scipy.__version__)==('1.6.1','2.2.6','1.15.3')
 specs=[]
 for code,wrapper,storage,(rank,outputs),weighted in itertools.product(range(9),range(5),range(2),[(1,1),(2,1),(2,3)],range(2)):
  for mapping in range(4 if outputs==3 else 3):
   prefit=(wrapper+storage+mapping+weighted)%2
   # Prefitting sparse-incompatible multi-task constructors is itself invalid.
   if code==5 and wrapper==4:prefit=0
   seed=3 if (wrapper+mapping+weighted)%2==0 else 17
   specs.append((code,wrapper,storage,rank,outputs,weighted,seed,prefit,mapping))
 for code,wrapper,storage,outputs,weighted in itertools.product([0,1,2,3,7,8],range(5),range(2),[1,3],[2,3]):
  specs.append((code,wrapper,storage,1 if outputs==1 else 2,outputs,weighted,17,(wrapper+storage)%2,0))
 accepted=[];rejected=[];notes=set();ranks={};expanded=0
 for number,(code,wrapper,storage,rank,outputs,weighted,seed,prefit,mapping) in enumerate(specs,1):
  rng=np.random.RandomState(seed+30117);x=rng.uniform(-2,2,(24,4));x[rng.uniform(size=x.shape)<.2]=0
  y=np.column_stack([6+2*x[:,0]-.3*x[:,1]+.05*rng.normal(size=24),4+.2*x[:,1]+.4*x[:,2],5-.4*x[:,0]+.7*x[:,3]])[:,:outputs]
  w=(1+np.arange(24)%3).astype(float);w[::5]=0
  if weighted==2:w[1::4]*=-.2
  if weighted==3:w=-w
  q=rng.uniform(-2,2,(7,4));q[0]=0
  proto=regressor(leaf(code,seed),wrapper)
  if prefit:
   pre=y+50
   if code==5 and pre.shape[1]==1:pre=np.repeat(pre,2,axis=1)
   if code in [6,7]:pre=pre[:,:1]
   with warnings.catch_warnings():
    warnings.simplefilter('ignore');proto.fit(2*x,pre.ravel() if pre.shape[1]==1 else pre)
  model=TransformedTargetRegressor(regressor=proto,transformer=target_transform(mapping),check_inverse=mapping!=3)
  features=csr_matrix(x) if storage else x;truth=y[:,0] if rank==1 else y
  error=None;response=io.StringIO()
  def emit(a,stream=response):stream.write(' '.join(format(float(v),'.17g') for v in np.asarray(a).ravel(order='F'))+'\n')
  def check(a):response.write(str(np.size(a))+'\n');emit(a)
  with warnings.catch_warnings(record=True) as caught:
   warnings.simplefilter('always')
   try:model.fit(features,truth,**({weight_path(proto):w} if weighted else {}))
   except (ValueError,TypeError,AttributeError) as e:error=str(e)
   status=0 if error else 1
   if error is None:
    try:
     check(model.predict(q));check(model.predict(csr_matrix(q)))
     check(model.regressor_.predict(q));check(model.regressor_.predict(csr_matrix(q)))
     target=truth[:7];check([model.score(q,target,sample_weight=w[:7]),model.score(csr_matrix(q),target,sample_weight=w[:7])])
     if rank==1:check(model.predict(q))
     transformed=model.transformer_.transform(y);columns=transformed.shape[1];child_rank=1 if columns==1 else 2
     check([model._training_dim,outputs,columns,model.n_features_in_]);inspect(model.regressor_,transformed.ravel() if columns==1 else transformed,check)
     ranks[str(child_rank)]=ranks.get(str(child_rank),0)+1;expanded+=mapping==2
    except (ValueError,TypeError,AttributeError) as e:error=str(e);status=2
   notes.update(type(v.message).__name__+': '+str(v.message) for v in caught)
  entry=io.StringIO();entry.write(' '.join(map(str,[code,wrapper,storage,rank,outputs,weighted,seed,prefit,mapping,status]))+'\n')
  for a in [x,y,w,q]:emit(a,entry)
  if status!=0:entry.write(response.getvalue())
  if status==1:accepted.append(entry.getvalue())
  else:
   target=OUT/f'rejected_{number}.txt';target.write_text('1\n'+entry.getvalue());rejected.append(dict(case=number,path=str(target),sha256=sha(target),message=error,stage='fit' if status==0 else 'query'))
  if number%200==0:print('nested target Source',number,'/',len(specs),flush=True)
 path.write_text(str(len(accepted))+'\n'+''.join(accepted));result=dict(configurations=len(specs),accepted=len(accepted),rejected=rejected,training_ranks=ranks,expanded_targets=expanded,warnings=sorted(notes),weight_adapter='Native explicit Pipeline weights correspond to sklearn named final-step fit parameters, recursively through nested pipelines and target wrappers.')
 (OUT/'source_summary.json').write_text(json.dumps(result,indent=2)+'\n');return result

def main():
 OUT.mkdir(exist_ok=True);summary=oracle(OUT/'reference.txt');profiles(summary)

def profiles(summary):
 fc=Path('C:/Programs/Octave-11.1.0/mingw64/bin/gfortran.exe');fpm=ROOT/'validation/tools/fpm-0.14.0.exe'
 shim=ROOT/'validation/results/range_parameters/deps_fresh/windows_locale_copy.o'
 env=dict(os.environ,PATH=str(fc.parent)+os.pathsep+os.environ['PATH'],OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
 work=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp(prefix='fsklearn-nested-target-'));(OUT/'workspace.txt').write_text(str(work)+'\n')
 tests=['test_nested_target','test_transformed_target','test_target_csr','test_target_joint','test_target_parameters','test_target_joint_search','test_target_matrix_selection','test_pipeline','test_pipeline_mixed','test_pipeline_matrix','test_frozen','test_target_pipeline','test_bagging_joint','test_ridge_solver','test_ridge_estimator_solvers','test_ridge_signed_lsqr','test_ridge_stochastic','test_positive_linear','test_linear']
 modules=['sklearn_ridge_solver','sklearn_ridge_estimator_core','sklearn_compose']
 sources=[*ROOT.glob('src/*.f90'),*ROOT.glob('src/*.c'),*ROOT.glob('test/*.f90'),*ROOT.glob('app/*.f90'),*ROOT.glob('example/*.f90'),*ROOT.glob('validation/*.py'),ROOT/'fpm.toml',ROOT/'LICENSE',ROOT/'THIRD_PARTY_NOTICES.md',fc,fpm,shim,OUT/'reference.txt',OUT/'source_summary.json',ROOT/'validation/results/target_pipeline/reference.txt',ROOT/'validation/results/target_pipeline/joint_reference.txt',OUT/'lsqr_reference.txt',OUT/'lsqr_summary.json',*[Path(v['path']) for v in summary['rejected']]]
 sources += [ROOT/p for p in subprocess.run(['git','ls-files','vendor'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.splitlines()]
 frozen={str(p.resolve()):sha(p) for p in sources}
 official=[Path(sklearn.__file__).parent/p for p in ['ensemble/_weight_boosting.py','tree/_tree.pyx','tree/_classes.py','tree/_partitioner.pyx','tree/_splitter.pyx','tree/_criterion.pyx','ensemble/_bagging.py','ensemble/_base.py','linear_model/_ridge.py','linear_model/_base.py','linear_model/_coordinate_descent.py','neighbors/_regression.py','kernel_ridge.py','compose/_target.py','metrics/_regression.py','utils/validation.py','preprocessing/_data.py','multioutput.py','multiclass.py','pipeline.py','naive_bayes.py','linear_model/_stochastic_gradient.py','neural_network/_multilayer_perceptron.py','svm/src/libsvm/svm.cpp','svm/_libsvm.pyx','svm/_libsvm_sparse.pyx']]
 official += [Path(scipy.__file__).parent/'special/_logsumexp.py']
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
 (consumer/'app/main.f90').write_text((ROOT/'test/test_nested_target.f90').read_text().replace('program test_nested_target','program test_nested_target\n use sklearn,only:frozen_estimator',1))
 (consumer/'fpm.toml').write_text('name="nested-target-consumer"\nversion="0.1.0"\n[dependencies]\nfscikit-learn={path="'+ROOT.as_posix()+'"}\n')
 cmd=[fpm,'run','--compiler','gfortran.exe','--c-compiler','gcc.exe','--c-flag','-std=c99 -Wall -Wextra -Werror','--flag','-fcheck=all -fbacktrace -ffpe-trap=invalid,zero,overflow','--link-flag','-static-libgfortran '+shim.as_posix()+' -Wl,--wrap=setlocale','--jobs','4']
 with (OUT/'package.log').open('w') as log:p=run(cmd,cwd=consumer,stdout=log,stderr=subprocess.STDOUT)
 result['package_returncode']=p.returncode;save();assert p.returncode==0,'See package.log'
 assert 'nested target native passed' in (OUT/'package.log').read_text()
 deps=work/'deps';deps.mkdir(exist_ok=True);archives=list((consumer/'build').rglob('libnested-target-consumer.a'));assert len(archives)==1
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
    if test=='test_nested_target':commands += [[exe,OUT/'reference.txt'],[exe,'memory']]
    if test=='test_bagging_composition':commands += [[exe,ROOT/'validation/results/bagging_composition/reference.txt']]
    if test=='test_bagging_multioutput':commands += [[exe,ROOT/'validation/results/bagging_multioutput/reference.txt']]
    if test=='test_bagging_joint':commands += [[exe,ROOT/'validation/results/target_pipeline/joint_reference.txt']]
    if test=='test_target_pipeline':commands += [[exe,ROOT/'validation/results/target_pipeline/reference.txt']]
    if test=='test_ridge_signed_lsqr':commands += [[exe,OUT/'lsqr_reference.txt']]
    for cmd in commands:
     p=run(cmd,capture_output=True,text=True);r['tests'].append(dict(command=list(map(str,cmd)),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode==0,r['tests'][-1]
    if test=='test_nested_target':
     for mode,message in [('classifier','unsupported TransformedTargetRegressor regressor'),('transformer','unsupported TransformedTargetRegressor regressor')]:
      p=run([exe,mode],capture_output=True,text=True);r['guards'].append(dict(mode=mode,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save();assert p.returncode and message in p.stdout and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
   exe=folder/'test_nested_target.exe'
   for rejected in summary['rejected']:
    p=run([exe,rejected['path']],capture_output=True,text=True)
    r['guards'].append(dict(mode='Source rejection '+str(rejected['case']),returncode=p.returncode,stdout=p.stdout,stderr=p.stderr));save()
    allowed=['no joint multi-target fit','no native regressor','unsupported regressor','requires matrix targets','requires one response','no native CSR','does not accept sample_weight','no native weighted fit','no native matrix fit bridge','nonnegative','negative weights','TransformedTargetRegressor score predictions must be finite','X contains NaN or infinity']
    if rejected['stage']=='query':assert 'TransformedTargetRegressor score predictions must be finite' in p.stdout
    assert p.returncode and any(message in p.stdout for message in allowed) and not any(v in p.stderr for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])
  r['status']='complete';save();print(name,'PASS',flush=True)
 assert frozen=={p:sha(p) for p in frozen},'frozen inputs changed'
 result['status']='complete';save();print('nested target final PASS',flush=True)




if __name__=='__main__':main()
