"""Raw sklearn PairwiseKernel reference data and strict native comparisons."""
from pathlib import Path
import argparse, hashlib, json, subprocess, warnings
import numpy as np
import sklearn, scipy
from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.gaussian_process.kernels import PairwiseKernel, ConstantKernel as C, WhiteKernel as W
from sklearn.base import clone

ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
METRICS=['linear','rbf','poly','polynomial','sigmoid','cosine','laplacian','additive_chi2','chi2','precomputed','callback']
FIELDS=['matrix','cross','diag','theta','bounds','gradient','raw','f0','f1','rawgrad','prediction','std','probability','likelihood']

def fixtures():
    cases=[]
    def add(**kw):
        c=dict(seed=7,p=3,metric=1,fixed=0,expression=0,operation=0,update=0,gamma=.7,degree=3.,coef0=1.,data=0)
        c.update(kw);cases.append(c)
    for seed in [7,42]:
        for p in [1,3]:
            for metric in range(11):
                for fixed in [0,1]:
                    for gamma in [.3,1.7]:
                        for expression in range(4):add(seed=seed,p=p,metric=metric,fixed=fixed,gamma=gamma,expression=expression)
            for metric in [i for i in range(11) if i!=9]:
                for fixed in [0,1]:
                    for operation in [1,2]:add(seed=seed,p=p,metric=metric,fixed=fixed,operation=operation,expression=1)
        for metric in range(11):
            for update in [1,2,3,4]:add(seed=seed,metric=metric,update=update)
            for fixed in [0,1]:add(seed=seed,metric=metric,fixed=fixed,gamma=0.)
        for metric in [i for i in range(11) if i!=9]:
            for fixed in [0,1]:add(seed=seed,metric=metric,fixed=fixed,data=1)
        for metric in [0,5]:
            for fixed in [0,1]:add(seed=seed,metric=metric,fixed=fixed,data=1,operation=2)
        for metric in [7,8]:
            for operation in [0,1,2]:add(seed=seed,metric=metric,operation=operation,data=2)
        for fixed in [0,1]:
            for expression in range(4):add(seed=seed,metric=9,fixed=fixed,expression=expression,operation=3)
            add(seed=seed,metric=9,fixed=fixed,operation=4)
    return cases

def arrays(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(6,c['p']));q=rng.normal(size=(3,c['p']))
    if c['metric'] in [7,8] and c['data']!=2:x=np.abs(x);q=np.abs(q)
    if c['data']==1:x[0]=0;q[0]=0
    if c['metric']==9 and c['operation']==3:
        base=rng.normal(size=(6,3));x=base@base.T;q=rng.normal(size=(6,2))
    if c['metric']==9 and c['operation']==4:x=rng.uniform(size=(6,1));q=rng.uniform(size=(3,1))
    y=np.sin(x[:,0])+.2*np.sum(x,axis=1);labels=(x[:,0]>np.median(x[:,0])).astype(int)
    return x,q,y,labels

def encode(c):
    x,q,y,labels=arrays(c)
    header=[len(x),x.shape[1],len(q),q.shape[1],c['metric'],c['fixed'],c['expression'],c['operation'],c['update'],c['gamma'],c['degree'],c['coef0']]
    return ' '.join(map(str,header))+'\n'+'\n'.join(' '.join(format(v,'.17g') for v in a.ravel(order='F')) for a in [x,q,y,labels])+'\n'

def callback(a,b,gamma):
    gamma=float(np.asarray(gamma).ravel()[0])
    return np.exp(-gamma*np.sum((a-b)**2))+.2*np.sum(a*b)

def source(c):
    x,q,y,labels=arrays(c);metric=callback if c['metric']==10 else METRICS[c['metric']]
    kernel=PairwiseKernel(gamma=c['gamma'],metric=metric,gamma_bounds='fixed' if c['fixed'] else (1.e-5,1.e5),pairwise_kernels_kwargs=None if c['metric']==10 else dict(degree=c['degree'],coef0=c['coef0']))
    updates={1:dict(gamma=.3),2:dict(gamma_bounds='fixed'),3:dict(metric='linear'),4:dict(gamma_bounds=(.02,2.))}
    if c['update']:kernel.set_params(**updates[c['update']])
    leaf=kernel
    if c['expression']==1:kernel=C(1.3)*leaf+W(.03)
    if c['expression']==2:kernel=leaf**2
    if c['expression']==3:kernel=C(1.3)+leaf
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            result=dict(accepted=True,stationary=bool(kernel.is_stationary()),vector_input=bool(kernel.requires_vector_input))
            actual=dict(matrix=np.empty((0,0)),cross=np.empty((0,0)),diag=np.empty(0),theta=kernel.theta,bounds=np.asarray(kernel.bounds).reshape((-1,2)),gradient=np.empty((0,0,0)),raw=np.empty((0,0)),f0=np.empty((0,0)),f1=np.empty((0,0)),rawgrad=np.empty((0,0,0)),prediction=np.empty(0),std=np.empty(0),probability=np.empty((0,0)),likelihood=np.array(0.))
            if c['operation']==4:actual['diag']=kernel.diag(x)
            else:
                actual.update(matrix=kernel(x),cross=kernel(x,q),gradient=kernel(x,eval_gradient=True)[1],raw=leaf(x),rawgrad=leaf(x,eval_gradient=True)[1])
                if c['operation']!=3:actual['diag']=kernel.diag(x)
                t=np.log(np.array([leaf.gamma]));base=clone(leaf);base.gamma=np.exp(t);actual['f0']=base(x)
                shifted=clone(leaf);shifted.gamma=np.exp(t+1.e-10);actual['f1']=shifted(x)
                if c['operation']==1:
                    reg=GaussianProcessRegressor(kernel=kernel,alpha=.1,optimizer=None).fit(x,y)
                    actual['prediction'],actual['std']=reg.predict(q,return_std=True);actual['likelihood']=np.array(reg.log_marginal_likelihood_value_)
                elif c['operation']==2:
                    clf=GaussianProcessClassifier(kernel=kernel,optimizer=None).fit(x,labels)
                    actual['prediction']=clf.predict(q).astype(float);actual['probability']=clf.predict_proba(q);actual['likelihood']=np.array(clf.log_marginal_likelihood_value_)
            result.update(values={k:np.asarray(v).tolist() for k,v in actual.items()},shapes={k:list(np.shape(v)) for k,v in actual.items()})
        except Exception as error:result=dict(accepted=False,error_type=type(error).__name__,message=str(error))
    result['warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
    return result

def sigmoid_certificate(c,actual,target):
    """Certify only one-ulp sigmoid values amplified by Source's 1e-10 step.

    Every non-gradient field still has to pass its ordinary strict comparison.
    Both raw derivatives and both expression chain rules are independently
    reconstructed. No general gradient tolerance is enlarged.
    """
    try:
        assert c['metric']==4 and c['update']!=3 and c['operation']!=4
        assert actual['rawgrad'].shape[-1]==target['rawgrad'].shape[-1]==1
        eps=np.finfo(float).eps;h=1.e-10;ulp_max=0.
        for field in ['raw','f0','f1']:
            a,s=actual[field],target[field]
            assert a.shape==s.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(s))
            ulp=np.spacing(np.maximum(np.abs(a),np.abs(s)))
            assert np.all(np.abs(a-s)<=ulp)
            ulp_max=max(ulp_max,float(np.max(np.abs(a-s)/ulp)))
        ng=actual['rawgrad'][:,:,0];sg=target['rawgrad'][:,:,0]
        assert np.array_equal(ng,(actual['f1']-actual['f0'])/h)
        assert np.array_equal(sg,(target['f1']-target['f0'])/h)
        base_bound=(np.abs(actual['f1']-target['f1'])+np.abs(actual['f0']-target['f0']))/h
        assert np.all(np.abs(ng-sg)<=base_bound+32*eps*(np.abs(ng)+np.abs(sg)))
        def expression(raw,g):
            if c['expression']==0:return g[:,:,None]
            if c['expression']==1:return np.stack([1.3*raw,1.3*g,.03*np.eye(len(raw))],axis=2)
            if c['expression']==2:return (2*raw*g)[:,:,None]
            return np.stack([np.full_like(raw,1.3),g],axis=2)
        native_formula=expression(actual['raw'],ng);source_formula=expression(target['raw'],sg)
        assert np.allclose(actual['gradient'],native_formula,atol=0,rtol=16*eps)
        assert np.allclose(target['gradient'],source_formula,atol=0,rtol=16*eps)
        raw_error=np.abs(actual['raw']-target['raw'])
        if c['expression']==0:bound=base_bound[:,:,None]
        elif c['expression']==1:bound=np.stack([1.3*raw_error,1.3*base_bound,np.zeros_like(base_bound)],axis=2)
        elif c['expression']==2:bound=(2*(np.abs(actual['raw'])*base_bound+np.abs(sg)*raw_error))[:,:,None]
        else:bound=np.stack([np.zeros_like(base_bound),base_bound],axis=2)
        rounding=32*eps*(np.abs(actual['gradient'])+np.abs(target['gradient']))
        assert np.all(np.abs(actual['gradient']-target['gradient'])<=bound+rounding)
        return dict(max_value_ulp=ulp_max,max_value_error=max(float(np.max(np.abs(actual[f]-target[f]))) for f in ['raw','f0','f1']),max_raw_gradient_error=float(np.max(np.abs(ng-sg))),max_expression_gradient_error=float(np.max(np.abs(actual['gradient']-target['gradient']))),max_propagated_bound=float(np.max(bound+rounding)),raw_finite_differences='exact',expression_chain_rules='verified')
    except AssertionError:return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    sources=[Path(sklearn.__file__).parent/p for p in ['gaussian_process/kernels.py','gaussian_process/_gpr.py','gaussian_process/_gpc.py','metrics/pairwise.py','base.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_pairwise_driver.f90'),source_hashes={str(p):sha(p) for p in sources},cases=[],failures=[],matching_rejections=[],sigmoid_roundoff_certificates=[])
    cache={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text());assert old['status'] in ['passed','passed_with_sigmoid_roundoff','source_generated']
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        cache={c['case']:c for c in old['cases']}
    if args.executable:report['executable_sha256']=sha(args.executable)
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for number,c in enumerate(fixtures(),1):
        case=str(number);path=out/(case+'.txt');path.write_text(encode(c));h=sha(path)
        if cache:
            previous=cache[case];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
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
                lines=output.read_text().splitlines();assert len(lines)==15
                header=list(map(int,lines[0].split()));assert bool(header[-2])==expected['stationary'] and bool(header[-1])==expected['vector_input']
                actuals={};targets={};bad=[]
                for i,field in enumerate(FIELDS,1):
                    actual=np.fromstring(lines[i],sep=' ').reshape(expected['shapes'][field],order='F');target=np.asarray(expected['values'][field]).reshape(expected['shapes'][field])
                    actuals[field]=actual;targets[field]=target
                    tolerance=2.e-7 if field in ['gradient','rawgrad'] else (2.e-9 if field in ['prediction','std','probability','likelihood'] else 2.e-12)
                    if not np.allclose(actual,target,atol=tolerance,rtol=tolerance,equal_nan=True):bad.append(field)
                if bad and set(bad)<=set(['gradient','rawgrad']):
                    certificate=sigmoid_certificate(c,actuals,targets)
                    if certificate:
                        # Negative controls ensure this cannot hide an incorrect
                        # derivative or values outside the one-ulp restriction.
                        altered=dict(actuals);altered['rawgrad']=actuals['rawgrad']+1
                        assert sigmoid_certificate(c,altered,targets) is None
                        altered=dict(actuals);altered['f0']=targets['f0'].copy()
                        altered['f0'][0,0]=np.nextafter(np.nextafter(targets['f0'][0,0],np.inf),np.inf)
                        assert sigmoid_certificate(c,altered,targets) is None
                        certificate.update(case=case,fields=bad,negative_controls='incorrect derivative and two-ulp values rejected')
                        report['sigmoid_roundoff_certificates'].append(certificate);bad=[]
                for field in bad:report['failures'].append(dict(case=case,field=field,max_error=float(np.max(np.abs(actuals[field]-targets[field])))))
                item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if number%100==0:save();print(number,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else ('source_generated' if args.source_only else ('passed_with_sigmoid_roundoff' if report['sigmoid_roundoff_certificates'] else 'passed'));save();print(len(report['cases']),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'unexplained differences;',len(report['sigmoid_roundoff_certificates']),'sigmoid roundoff certificates',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
