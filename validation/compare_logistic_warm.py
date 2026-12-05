"""Repeated LogisticRegression fits, public coefficient seeds and clone boundaries."""
from pathlib import Path
import argparse,hashlib,itertools,json,os,subprocess,tempfile,warnings
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

MODES=[(2,'auto'),(2,'ovr'),(2,'multinomial'),(3,'ovr'),(3,'multinomial'),(5,'auto')]

def stage(k,mode,intercept=1,storage=0,weighted=1,variant=0,**extra):
    return dict(k=k,mode=mode,intercept=intercept,storage=storage,weighted=weighted,variant=variant,
                p=3,warm=1,reset=0,seed=0,cw=0,C=.7,tol=1e-8,maxiter=2,label_shift=0,**extra)

def fixtures():
    for (k,mode),intercept,weighted,storage in itertools.product(MODES,range(2),range(2),range(2)):
        stages=[]
        for i,(C,cap) in enumerate(zip([.7,.09,2.,.3],[2,2,5,200])):
            s=stage(k,mode,intercept,(storage+i)%4,weighted,i)
            s.update(C=C,maxiter=cap,warm=int(i!=3),cw=(len(stages)+k+storage)%3)
            stages.append(s)
        yield dict(kind='repeated',stages=stages)
    for k,mode in MODES:
        for kind in ['enable','clone','intercept_switch','label_shift']:
            stages=[stage(k,mode,variant=i,storage=i%4) for i in range(3)]
            if kind=='enable':stages[0]['warm']=0
            if kind=='clone':stages[1]['reset']=1
            if kind=='intercept_switch':stages[1]['intercept']=0
            if kind=='label_shift':
                stages[1]['label_shift']=101;stages[2]['label_shift']=-34
            yield dict(kind=kind,stages=stages)
        for intercept in range(2):
            stages=[stage(k,mode,intercept),stage(k,mode,intercept,storage=3,variant=1)]
            stages[1]['seed']=1
            yield dict(kind='public_seed',stages=stages)
        stages=[stage(k,mode),stage(k,mode,storage=3)]
        for s in stages:s['maxiter']=0
        yield dict(kind='zero_cap',stages=stages)
    for first,second,mode in [(3,2,'auto'),(3,2,'ovr'),(3,2,'multinomial'),(2,3,'auto'),(2,3,'ovr'),(2,3,'multinomial'),(5,3,'ovr'),(5,3,'auto')]:
        yield dict(kind='class_shape',stages=[stage(first,mode),stage(second,mode,storage=3)])
    for k,mode in MODES[:5]:
        for width in [2,4]:
            s=stage(k,mode,storage=3);s['p']=width
            yield dict(kind='feature_shape',stages=[stage(k,mode),s])
    for seed,intercept in [(2,1),(3,1),(3,0)]:
        s=stage(3,'multinomial',intercept=intercept,storage=3);s['seed']=seed
        yield dict(kind='deleted_public_array',stages=[stage(3,'multinomial'),s])

def data(s):
    rng=np.random.RandomState(1930+s['k']+17*s['variant']);n=61;p=s['p'];k=s['k']
    x=rng.normal(size=(n,p));x[abs(x)<.3]=0;query=rng.normal(size=(9,p))
    index=(x@rng.normal(size=(p,k))+rng.normal(size=(n,k))).argmax(axis=1);index[:3*k]=np.tile(np.arange(k),3)
    labels=np.arange(k)*13-7+s['label_shift'];y=labels[index];weight=rng.uniform(.2,2.,n);weight[::19]=0
    cw=None if s['cw']==0 else 'balanced' if s['cw']==1 else {int(label):.4+.3*j for j,label in enumerate(labels)}
    rows=1 if k==2 else k
    coef=np.arange(rows*p,dtype=float).reshape(rows,p)/17-.3;bias=np.linspace(-.2,.3,rows)
    return x,query,y,weight,labels,cw,coef,bias

def write_input(path,stages):
    lines=[str(len(stages))]
    for s in stages:
        x,q,y,w,labels,cw,coef,bias=data(s)
        lines+=[' '.join(map(str,[len(y),s['p'],len(q),s['intercept'],s['storage'],s['weighted'],s['warm'],s['reset'],s['seed'],s['cw'],len(labels)])),
                ' '.join(map(str,[s['C'],s['tol'],s['maxiter']])),s['mode']]
        lines+=[' '.join(format(v,'.17g') for v in row) for row in np.vstack([x,q])]
        lines+=[' '.join(map(str,y)),' '.join(format(v,'.17g') for v in w)]
        if s['cw']==2:lines+=[' '.join(map(str,labels)),' '.join(format(cw[int(v)],'.17g') for v in labels)]
        if s['seed']==1:
            lines+=[' '.join(map(str,coef.shape))]+[' '.join(format(v,'.17g') for v in row) for row in coef]
            lines+=[' '.join(format(v,'.17g') for v in bias)]
    path.write_text('\n'.join(lines)+'\n')

def source_fit(stages,solver='lbfgs'):
    model=LogisticRegression(solver=solver);records=[];failure=None;caught=[]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for number,s in enumerate(stages):
            x,q,y,w,labels,cw,coef,bias=data(s)
            if s['reset']:model=clone(model)
            model.set_params(C=s['C'],tol=s['tol'],max_iter=s['maxiter'],fit_intercept=bool(s['intercept']),
                             warm_start=bool(s['warm']),multi_class=s['mode'],class_weight=cw)
            if s['seed']==1:model.coef_=coef.copy();model.intercept_=bias.copy()
            elif s['seed']==2 and hasattr(model,'coef_'):del model.coef_
            elif s['seed']==3 and hasattr(model,'intercept_'):del model.intercept_
            operand=csr_matrix(x) if s['storage']%2 else x;query=csr_matrix(q) if s['storage']>=2 else q
            try:
                model.fit(operand,y,sample_weight=w if s['weighted'] else None)
                z=model.decision_function(query)
                if z.ndim==1:z=z[:,None]
                records.append(dict(classes=model.classes_,coef=model.coef_.copy(),bias=model.intercept_.copy(),
                                    decision=z,probability=model.predict_proba(query),prediction=model.predict(query),iterations=model.n_iter_.copy()))
            except (ValueError,AttributeError) as error:
                failure=dict(stage=number,error=type(error).__name__,message=str(error));break
    return records,failure,[str(item.message) for item in caught]

def parse_output(path):
    if not path.exists():return []
    lines=path.read_text().splitlines();records=[]
    assert len(lines)%8==0,lines[-8:]
    for i in range(0,len(lines),8):
        stage,niter,k,rows,p,heads,decisions=map(int,lines[i].split())
        values=[np.fromstring(line,sep=' ') for line in lines[i+1:i+8]]
        records.append(dict(classes=values[0],coef=values[1].reshape((rows,p),order='F'),bias=values[2],
                            decision=values[3].reshape((-1,decisions),order='F'),probability=values[4].reshape((-1,k),order='F'),
                            prediction=values[5],iterations=values[6],niter=niter))
    return records

def run(executable,report,start=0,limit=None,solver='lbfgs'):
    import sklearn.linear_model._logistic as source
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p):sha(p) for p in [executable,Path(__file__),Path(source.__file__)]};records=[]
    with tempfile.TemporaryDirectory(prefix='fsklearn-logistic-warm-inputs-') as directory:
        inp=Path(directory)/'input.txt';out=Path(directory)/'output.txt'
        for number,config in enumerate(fixtures()):
            if number<start or limit is not None and number>=start+limit:continue
            write_input(inp,config['stages']);expected,error,caught=source_fit(config['stages'],solver)
            native=subprocess.run([str(executable),str(inp),str(out),solver],stdin=subprocess.DEVNULL,capture_output=True,text=True)
            actual=parse_output(out);differences=[];metrics=[]
            if bool(native.returncode)!=bool(error):differences.append('rejection')
            if error and native.returncode and 'logistic warm' not in native.stdout+native.stderr:differences.append('rejection reason')
            if len(actual)!=len(expected):differences.append('completed stages')
            for stage,(wanted,got) in enumerate(zip(expected,actual)):
                errors={}
                for name,value in wanted.items():
                    other=got[name]
                    if value.shape!=other.shape:differences.append(f'{stage}:{name} shape');continue
                    if name in ['classes','prediction','iterations']:
                        if not np.array_equal(value,other):differences.append(f'{stage}:{name}')
                    elif not np.allclose(value,other,rtol=3e-7,atol=3e-9,equal_nan=True):differences.append(f'{stage}:{name}')
                    errors[name]=float(np.max(abs(value-other)))
                if got['niter']!=int(max(wanted['iterations'])):differences.append(f'{stage}:iteration summary')
                metrics.append(errors)
            records.append(dict(case=number,config=config,differences=differences,metrics=metrics,source_error=error,
                source_warnings=caught,completed_stages=len(expected),native_returncode=native.returncode,
                source_expected=[{key:value.tolist() for key,value in item.items()} for item in expected],
                native_output=out.read_text() if out.exists() else '',stdout=native.stdout,stderr=native.stderr))
    assert frozen=={p:sha(p) for p in frozen}
    failures=[item['case'] for item in records if item['differences']]
    report.parent.mkdir(parents=True,exist_ok=True)
    result=dict(solver=solver,configurations=len(records),successful_fits=sum(item['completed_stages'] for item in records),
                paired_rejections=sum(bool(item['source_error']) and item['native_returncode']!=0 for item in records),
                failures=failures,records=records,inputs_sha256=frozen)
    report.write_text(json.dumps(result,indent=2)+'\n')
    print('Logistic warm starts:',len(records),'cases;',result['successful_fits'],'fits; strict differences:',failures,flush=True)
    return not failures

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--start',type=int,default=0);ap.add_argument('--limit',type=int);ap.add_argument('--solver',choices=['lbfgs','newton-cg','newton-cholesky'],default='lbfgs');a=ap.parse_args()
    raise SystemExit(not run(a.executable.resolve(),a.report,a.start,a.limit,a.solver))
