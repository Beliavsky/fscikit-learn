"""Averaging-control dense/CSR SGDOneClassSVM sequences against installed sklearn."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,warnings
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
import scipy
import sklearn
from sklearn.linear_model import SGDOneClassSVM
from compare_linear_svm import sparse_input
from compare_linear_svr_dual import csr_payload


def fixtures():
    for seed,layout,schedule,pattern,workflow,train_mode in itertools.product([0,42],
            ['csr','reverse','duplicates','zeros'],['constant','optimal','invscaling','adaptive'],
            ['threshold','toggle','delayed','toggle_delayed'],
            ['partial','warm','cold','mixed','public','initial'],['csr','dense','mixed']):
        yield dict(seed=seed,layout=layout,schedule=schedule,pattern=pattern,workflow=workflow,train_mode=train_mode)
    for seed,layout,schedule,workflow,train_mode in itertools.product([0,42],
            ['csr','reverse','duplicates','zeros'],['constant','optimal','invscaling','adaptive'],
            ['warm','initial'],['csr','dense','mixed']):
        yield dict(seed=seed,layout=layout,schedule=schedule,pattern='fresh_enable',workflow=workflow,train_mode=train_mode)


def sequence(c):
    rng=np.random.RandomState(c['seed']);p=5;n=14
    x=rng.normal(.4,.5,(n,p));x[rng.uniform(size=x.shape)<.5]=0;x[0]=0
    q=rng.normal(.4,.5,(9,p));q[rng.uniform(size=q.shape)<.5]=0
    weights=rng.uniform(.2,2,n);weights[::5]=0
    if c['seed']==42:weights[1::3]*=-1
    patterns=dict(threshold=[1,500,7,1000,3,1],toggle=[1,0,0,7,0,1],
                  delayed=[7,1,500,3,5000,1],toggle_delayed=[500,0,1,0,500,1],
                  fresh_enable=[0,1,0,7,1,0])
    operations=dict(partial=[1]*6,warm=[0,2,2,2,2,2],cold=[0,0,1,0,1,1],
                    mixed=[0,1,2,1,0,1],public=[0,5,8,2,7,1],initial=[3,2,7,1,5,1])
    options=dict(nu=.35,eta0=.02,power_t=.3,tol=None,max_iter=3,n_iter_no_change=3,
        average=patterns[c['pattern']][0],random_state=c['seed'],shuffle=c['seed']==42,
        fit_intercept=c['workflow']!='initial',learning_rate=c['schedule'])
    if c['schedule']=='adaptive':options.update(tol=1e-3,max_iter=30)
    stages=[]
    for i,(op,average) in enumerate(zip(operations[c['workflow']],patterns[c['pattern']])):
        a=x+.003*i;a[0]=0
        rep=1 if c['train_mode']=='csr' else 0 if c['train_mode']=='dense' else i%2
        stages.append((op,rep,average,sparse_input(a,c['layout']),weights.copy()))
    return options,stages,sparse_input(q,c['layout'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True);parser.add_argument('--diagnostic',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    files=[Path(__file__),args.executable,root/'src/sklearn_sgd_one_class.f90',root/'src/sklearn_legacy_rng.f90',
        root/'app/reference_sgd_one_class_controls_driver.f90',*[Path(sklearn.__file__).parent/p for p in
        ['linear_model/_stochastic_gradient.py','linear_model/_sgd_fast.pyx.tp','utils/_weight_vector.pyx.tp','utils/_seq_dataset.pyx.tp']]]
    hashes={str(p):sha(p) for p in files};cases=list(fixtures());expected=[];payload=str(len(cases))+'\n';stage_cases=[]
    for c in cases:
        options,stages,q=sequence(c);model=SGDOneClassSVM(**{k:v for k,v in options.items() if k!='n_iter_no_change'});model.n_iter_no_change=options['n_iter_no_change']
        payload+=' '.join(map(str,[len(stages),options['learning_rate'],options['nu'],options['eta0'],options['power_t'],
            -1 if options['tol'] is None else options['tol'],options['max_iter'],options['n_iter_no_change'],
            options['average'],options['random_state'],int(options['shuffle']),int(options['fit_intercept'])]))+'\n'
        for op,rep,average,x,w in stages:
            payload+=f'{op} {rep} {average}\n'+csr_payload(x)+csr_payload(q)+' '.join(format(v,'.17g') for v in w)+'\n'
            train=x if rep else x.toarray();model.warm_start=op in [2,5,7];model.average=average
            if op in [5,8]:model.coef_=np.full(x.shape[1],.13);model.offset_=np.array([-.07])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if op in [1,8]:model.partial_fit(train,sample_weight=w)
                elif op in [3,7]:model.fit(train,sample_weight=w,coef_init=np.full(x.shape[1],.1),offset_init=.2)
                elif op==4:model.fit_predict(train,sample_weight=w)
                else:model.fit(train,sample_weight=w)
            result=dict(coef=model.coef_,offset=model.offset_,decision=model.decision_function(q),samples=model.score_samples(q),
                predict=model.predict(q),dense_decision=model.decision_function(q.toarray()),dense_samples=model.score_samples(q.toarray()),
                dense_predict=model.predict(q.toarray()),state=[model.t_,model.n_iter_,model.n_features_in_])
            expected.append({k:np.asarray(v).ravel().tolist() for k,v in result.items()});stage_cases.append(c)
    run=subprocess.run([str(args.executable)],input=payload,capture_output=True,text=True)
    assert run.returncode==0,(run.stdout[-1000:],run.stderr[-2000:])
    lines=iter(run.stdout.splitlines());actual=[];checks=[];index=-1
    for line in lines:
        parts=line.split()
        if not parts:continue
        if parts[0]=='BEGIN':index+=1;actual.append({})
        elif parts[0]=='END':assert actual[index].keys()==expected[index].keys()
        else:
            field=parts[0];size=int(parts[1]);values=np.fromstring(next(lines),sep=' ');assert len(values)==size
            actual[index][field]=values.tolist();want=np.asarray(expected[index][field]);exact=field in ['state','predict','dense_predict']
            passed=values.shape==want.shape and (np.array_equal(values,want) if exact else np.allclose(values,want,atol=3e-8,rtol=3e-8))
            checks.append(dict(stage=index,field=field,passed=bool(passed),max_abs_error=float(np.max(np.abs(values-want),initial=0))))
    assert len(actual)==len(expected);assert hashes=={p:sha(p) for p in hashes};gaps=[c for c in checks if not c['passed']]
    report=dict(cases=cases,stages=stage_cases,checks=checks,gaps=gaps,actual=actual,expected=expected,hashes=hashes,
        strict_parity=not gaps,versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__))
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(len(cases),'sequences;',len(actual),'stages;',len(checks),'groups;',len(gaps),'gaps')
    if gaps:print(gaps[:12])
    raise SystemExit(bool(gaps) and not args.diagnostic)


if __name__=='__main__':main()
