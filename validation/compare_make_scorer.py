"""sklearn make_scorer oracle: frozen responses plus actual model selection."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='2')
import numpy as np
import sklearn
from sklearn.base import BaseEstimator,ClassifierMixin,RegressorMixin
from sklearn.metrics import make_scorer,mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_validate,learning_curve,validation_curve,permutation_test_score,GridSearchCV,RandomizedSearchCV


def checksum(y,response,scale=1.,offset=0.,pos_label=None,sample_weight=None):
    def total(a):
        a=np.asarray(a);v=np.sum(a if sample_weight is None else a*(sample_weight if a.ndim==1 else sample_weight[:,None]))
        return v+.01*a.ndim+(.001*a.shape[1] if a.ndim==2 else 0.)
    v=.1+sum(total(a) for a in response) if isinstance(response,list) else total(response)
    return v*scale+offset


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--exe',type=Path,required=True);ap.add_argument('--report',type=Path,required=True)
    a=ap.parse_args();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    frozen={str(p.resolve()):sha(p) for p in [a.exe,Path(__file__)]}
    rng=np.random.default_rng(306273);cases=accepted=rejected=values=warned=0;maximum=0.;by_task={};by_op={}
    def compare(v,e,ctx):
        nonlocal values,maximum
        v=np.asarray(v);e=np.asarray(e);assert v.shape==e.shape,(ctx,v.shape,e.shape)
        assert np.allclose(v,e,rtol=3e-11,atol=3e-12,equal_nan=True),(ctx,v,e)
        finite=np.isfinite(v)&np.isfinite(e)
        if finite.any():maximum=max(maximum,float(np.max(np.abs(v[finite]-e[finite]))))
        values+=v.size
    def run(task,x,training,y,op,methods,sign,kwargs,weight=None,rank=2,metric=1):
        n,p=x.shape;q=y.shape[1]
        bits=lambda v:' '.join(map(str,np.asarray(v,dtype=np.float64).view(np.int64)))
        lines=[op,f'{task} {n} {p} {q} {int(weight is not None)} {sign} {len(methods)} {len(kwargs)} {rank} {metric}']
        lines += [bits(row) for row in x]+[bits(row) for row in training]+[bits(row) for row in y]
        lines += [bits(np.ones(n) if weight is None else weight)]+list(methods)
        for name,value in kwargs.items():
            kind=5 if value is None else 4 if isinstance(value,str) else 3 if isinstance(value,bool) else 2 if isinstance(value,int) else 1
            lines += [f'{name} {kind}']
            if kind==4:lines += [value]
            elif kind!=5:lines += [bits([value])]
        return subprocess.run([str(a.exe)],input='\n'.join(lines)+'\n',capture_output=True,text=True,timeout=120)
    def case(task,x,training,y,op,methods,sign,kwargs,weight=None,rank=2,metric=1,model=None):
        nonlocal cases,accepted,rejected,warned
        cases+=1;ctx=(cases,task,op,methods,sign,kwargs,weight is not None,rank,metric)
        error=None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                method_kw={} if op=='direct_default' else dict(response_method=methods[0] if op=='direct_scalar' else methods)
                scorer=make_scorer(checksum if metric==1 else mean_squared_error,greater_is_better=sign>0,**method_kw,**kwargs)
                target=training[:,0] if rank==1 else training
                if task!=0:target=target.astype(int)
                if op.startswith('direct'):expected=[scorer(model,x,y[:,0] if rank==1 else y,**({} if weight is None else dict(sample_weight=weight)))]
                elif op=='cv':
                    r=cross_validate(model,x,target,cv=3,scoring=scorer,return_train_score=True,error_score='raise')
                    expected=[*r['test_score'],*r['train_score']]
                elif op=='curve':
                    tr,te=validation_curve(model,x,target,param_name='alpha',param_range=[.01,1.,10.],cv=3,scoring=scorer,error_score='raise')
                    expected=[*te.ravel('F'),*tr.ravel('F')]
                elif op=='learning':
                    sizes,tr,te=learning_curve(model,x,target,train_sizes=[.5,1.],cv=3,scoring=scorer,error_score='raise')
                    expected=[*te.ravel('F'),*tr.ravel('F')]
                elif op=='permutation':
                    score,perms,pvalue=permutation_test_score(model,x,target,cv=3,scoring=scorer,n_permutations=3,random_state=42)
                    expected=[score,pvalue,*perms]
                else:
                    kw=dict(cv=3,scoring=scorer,return_train_score=True,error_score='raise')
                    search=GridSearchCV(model,dict(alpha=[.01,1.,10.]),**kw) if op=='grid' else RandomizedSearchCV(model,dict(alpha=[.01,1.,10.]),n_iter=2,random_state=42,**kw)
                    search.fit(x,target);r=search.cv_results_
                    expected=[*r['mean_test_score'],*r['mean_train_score'],*r['rank_test_score'],search.best_index_,search.best_score_]
            except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError) as exc:error=exc
        warned+=bool(caught)
        native=run(task,x,training,y,op,methods,sign,kwargs,weight,rank,metric)
        if error is not None:
            assert native.returncode!=0,(ctx,'Source rejected but native accepted',str(error),native.stdout)
            rejected+=1
        else:
            assert native.returncode==0,(ctx,native.stdout,native.stderr)
            actual=np.fromstring(native.stdout,sep=' ');compare(actual,expected,ctx)
            accepted+=1;by_task[task]=by_task.get(task,0)+1;by_op[op]=by_op.get(op,0)+1
        print('make_scorer case:',ctx,'PASS',flush=True)
    method_sets=[['predict'],['predict_proba'],['decision_function'],['decision_function','predict_proba'],['predict_proba','predict'],['missing','predict'],[],['missing']]
    for task in range(8):
        variants=[(1,2),(1,3)] if task in [1,2] else [(1,2),(2,2),(3,3)]
        if task not in [0,2]:variants += [(1,1)]
        for q,nclasses in variants:
            if task==6 and q>1 and nclasses>2:continue
            n=24;x=rng.normal(size=(n,3));training=rng.normal(size=(n,q)) if task==0 else np.column_stack([np.resize(np.arange(nclasses),n) for _ in range(q)])
            if q>1 and nclasses==3:training[:,0]%=2
            y=rng.normal(size=(n,q)) if task==0 else np.roll(training,1,axis=0)
            dumped=run(task,x,training,y,'dump',[],1,{})
            assert dumped.returncode==0,(task,q,nclasses,dumped.stderr)
            rows=iter(dumped.stdout.splitlines());proba,decision=map(int,next(rows).split());metadata,count=map(int,next(rows).split())
            classes=None
            if metadata==1:classes=np.fromstring(next(rows),sep=' ',dtype=int);assert len(classes)==count
            elif metadata==2:
                classes=[]
                for _ in range(count):
                    width=int(next(rows));c=np.fromstring(next(rows),sep=' ',dtype=int);assert len(c)==width;classes.append(c)
            def response():
                listed,width,vector=map(int,next(rows).split())
                if listed:
                    result=[]
                    for _ in range(width):
                        cols=int(next(rows));v=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)]);assert v.shape==(n,cols);result.append(v)
                    return result
                v=np.array([np.fromstring(next(rows),sep=' ') for _ in range(n)]);assert v.shape==(n,width)
                return v[:,0] if vector else v
            prediction=response();prob=response() if proba else None;margin=response() if decision else None
            assert next(rows,None) is None
            namespace={'predict':lambda self,x:self.prediction}
            if proba:namespace['predict_proba']=lambda self,x:self.prob
            if decision:namespace['decision_function']=lambda self,x:self.margin
            for name,function in namespace.items():function.__name__=name
            model=type('FrozenResponse',(ClassifierMixin if task else RegressorMixin,BaseEstimator),namespace)()
            model.prediction=prediction;model.prob=prob;model.margin=margin
            if classes is not None:model.classes_=classes
            case(task,x,training,y,'direct_default',[],1,{},model=model)
            for method in ['predict','predict_proba','decision_function','invalid','default']:
                case(task,x,training,y,'direct_scalar',[method],1,{},model=model)
            for methods in [['predict'],['predict_proba']]:
                for pos in [0.,.5,True,None,'absent']:
                    case(task,x,training,y,'direct',methods,1,dict(pos_label=pos),model=model)
            for methods in method_sets:
                case(task,x,training,y,'direct',methods,1,{},model=model)
                case(task,x,training,y,'direct',methods,-1,dict(scale=1.7,offset=-.3),rng.uniform(.1,2.,n),model=model)
                for pos in [0,9999]:case(task,x,training,y,'direct',methods,1,dict(pos_label=pos),model=model)
    for q in [1,2,3]:
        x=rng.normal(size=(36,3));target=x@rng.normal(size=(3,q))+rng.normal(0,.1,(36,q))
        for op in ['cv','curve','learning','permutation','grid','random']:
            for sign in [-1,1]:
                for metric in [1,2]:case(0,x,target,target,op,['predict'],sign,{},rank=2,metric=metric,model=Ridge())
    x=rng.normal(size=(36,3));target=np.resize([0,1],36)[:,None]
    for op in ['cv','permutation']:
        for methods in [['predict'],['predict_proba'],['decision_function','predict_proba']]:
            for sign in [-1,1]:case(1,x,target,target,op,methods,sign,{},rank=1,model=GaussianNB())
    assert all(sha(p)==digest for p,digest in frozen.items())
    report=dict(verification_complete=True,sklearn=sklearn.__version__,cases=cases,accepted=accepted,source_rejections=rejected,warning_cases=warned,values_checked=values,max_absolute_error=maximum,accepted_by_task=by_task,accepted_by_operation=by_op,inputs_sha256=frozen,tolerance=dict(rtol=3e-11,atol=3e-12),oracle='actual sklearn make_scorer; frozen direct responses and actual model-selection fits')
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='inputs_sha256'}))


if __name__=='__main__':main()
