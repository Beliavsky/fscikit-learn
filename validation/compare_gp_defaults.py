"""Raw default/explicit/disabled GP optimizer comparisons against sklearn 1.6.1."""
from pathlib import Path
import argparse,hashlib,json,subprocess,warnings
from unittest.mock import patch
import numpy as np
import scipy,sklearn
from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
from sklearn.gaussian_process._gpc import _BinaryGaussianProcessClassifierLaplace as BinaryGPC
from sklearn.gaussian_process.kernels import RBF,Matern,ConstantKernel as C,WhiteKernel as W,DotProduct as D,PairwiseKernel

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
FIELDS=['theta','bounds','matrices','prediction','std','cov','probability','classes','likelihood']

def fixtures():
    return [dict(seed=s,p=p,family=f,code=k,opt=o,restarts=r) for s in [7,42] for p in [1,2] for f in [1,2,3] for k in range(7) for o in [-1,0,1] for r in [0,1]]

def arrays(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(scale=.3,size=(8,c['p']));q=rng.normal(scale=.3,size=(4,c['p']))
    x[:,0]=np.linspace(-3,3,8)+.03*rng.normal(size=8);q[:,0]=np.linspace(-2.5,2.5,4)
    y=np.sin(x[:,0])+.15*np.sum(x[:,1:],axis=1)
    if c['family']==3:y=np.column_stack([y,np.cos(x[:,0])-.1*np.sum(x[:,1:],axis=1)])
    else:y=y[:,None]
    labels=np.where(x[:,0]>0,7,-3) if c['seed']==7 else np.where(x[:,0]<-1,-3,np.where(x[:,0]<1,7,17))
    return x,q,y,labels

def encode(c):
    x,q,y,labels=arrays(c);header=[len(x),x.shape[1],len(q),c['family'],c['code'],c['opt'],c['restarts'],c['seed']]
    return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,q,y,labels])+'\n'

def make_kernel(c):
    p=c['p']
    return {0:lambda:None,1:lambda:RBF(.7,(.2,2.)),2:lambda:C(1.3,(.2,4.))*RBF(.7,(.2,2.))+W(.05,(.005,.3)),3:lambda:C(1.3,'fixed')*RBF(.7,'fixed'),4:lambda:Matern([.7]*p,(.2,2.),nu=1.5),5:lambda:PairwiseKernel(.7,(.2,2.),metric='rbf'),6:lambda:D(.7,(.2,2.))+W(.05,(.005,.3))}[c['code']]()

def source(c):
    x,q,y,labels=arrays(c);kwargs=dict(random_state=c['seed'],n_restarts_optimizer=c['restarts'])
    if c['code']>0:kwargs['kernel']=make_kernel(c)
    if c['opt']==0:kwargs['optimizer']=None
    if c['opt']==1:kwargs['optimizer']='fmin_l_bfgs_b'
    if c['family']!=2 and c['code']>0:kwargs.update(alpha=.05,normalize_y=c['seed']==42)
    model=GaussianProcessClassifier(**kwargs) if c['family']==2 else GaussianProcessRegressor(**kwargs)
    typ=BinaryGPC if c['family']==2 else GaussianProcessRegressor
    original=typ._constrained_optimization;calls=[]
    def observe(self,objective,initial,bounds):
        result=original(self,objective,initial,bounds)
        calls.append(dict(initial=initial.tolist(),theta=result[0].tolist(),objective=float(result[1])))
        return result
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            with patch.object(typ,'_constrained_optimization',observe):model.fit(x,labels if c['family']==2 else (y if c['family']==3 else y[:,0]))
            if c['family']==2:
                heads=model.base_estimator_.estimators_ if len(model.classes_)>2 else [model.base_estimator_]
                kernels=[e.kernel_ for e in heads];prediction=model.predict(q)[:,None].astype(float);std=np.empty((0,0));cov=np.empty((0,0,0));probability=model.predict_proba(q);classes=model.classes_
            else:
                kernels=[model.kernel_];prediction,std=model.predict(q,return_std=True);prediction=np.asarray(prediction).reshape((len(q),-1));std=np.asarray(std).reshape((len(q),-1));cov=model.predict(q,return_cov=True)[1].reshape((len(q),len(q),-1));probability=np.empty((0,0));classes=np.empty(0,dtype=int)
            values=dict(theta=np.column_stack([k.theta for k in kernels]),bounds=np.asarray(kernels[0].bounds).reshape((-1,2)),matrices=np.stack([k(x) for k in kernels],axis=2),prediction=prediction,std=std,cov=cov,probability=probability,classes=classes,likelihood=np.array(model.log_marginal_likelihood_value_))
            assert len(calls)%len(kernels)==0
            result=dict(accepted=True,optimizer_is_fmin=model.optimizer=='fmin_l_bfgs_b',heads=len(kernels),runs=len(calls)//len(kernels),optimizer_calls=calls,values={k:np.asarray(v).tolist() for k,v in values.items()},shapes={k:list(np.shape(v)) for k,v in values.items()})
        except Exception as e:result=dict(accepted=False,error_type=type(e).__name__,message=str(e))
    result['warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[Path(sklearn.__file__).parent/p for p in ['gaussian_process/_gpr.py','gaussian_process/_gpc.py','gaussian_process/kernels.py','base.py']]+[Path(scipy.__file__).parent/'optimize/_lbfgsb_py.py']
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_defaults_driver.f90'),source_hashes={str(p):sha(p) for p in sources},cases=[],failures=[],matching_rejections=[])
    cache={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text());assert old['status'] in ['passed','source_generated']
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        cache={c['case']:c for c in old['cases']}
    if args.executable:report['executable_sha256']=sha(args.executable)
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures(),1):
        case=str(number);path=out/(case+'.txt');path.write_text(encode(c));h=sha(path)
        if cache:
            prev=cache[case];assert prev['input_sha256']==h,'cache input mismatch';expected=prev['source']
        else:expected=source(c)
        (out/(case+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n');item=dict(case=case,fixture=c,input_sha256=h,source=expected)
        if not args.source_only:
            output=out/(case+'_actual.txt');native=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
            log=native.stdout+native.stderr;(out/(case+'_native.log')).write_text(log);item['native_returncode']=native.returncode
            if not expected['accepted']:
                if native.returncode and 'fscikit-learn:' in log and 'Fortran runtime error' not in log and 'SIGFPE' not in log:report['matching_rejections'].append(case)
                else:report['failures'].append(dict(case=case,field='rejection',log=log))
            elif native.returncode:report['failures'].append(dict(case=case,field='execution',log=log))
            else:
                lines=output.read_text().splitlines();assert len(lines)==10
                n,m,d,heads,classes,runs,opt,outputs=map(int,lines[0].split())
                for key,a,b in [('optimizer',bool(opt),expected['optimizer_is_fmin']),('heads',heads,expected['heads']),('runs',runs,expected['runs'])]:
                    if a!=b:report['failures'].append(dict(case=case,field=key,native=a,source=b))
                for i,field in enumerate(FIELDS,1):
                    actual=np.fromstring(lines[i],sep=' ').reshape(expected['shapes'][field],order='F');target=np.asarray(expected['values'][field]).reshape(expected['shapes'][field])
                    tolerance=0 if field=='classes' else 2.e-6
                    if not np.allclose(actual,target,atol=tolerance,rtol=tolerance,equal_nan=True):report['failures'].append(dict(case=case,field=field,max_error=float(np.max(np.abs(actual-target)))))
                item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if number%50==0:save();print(number,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else ('source_generated' if args.source_only else 'passed');save();print(len(report['cases']),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
