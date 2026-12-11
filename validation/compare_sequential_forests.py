"""Raw installed sklearn reference for matrix-target sequential selection."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score,mean_squared_error,get_scorer
from sklearn import config_context
from sklearn.utils.metadata_routing import MetadataRequest
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    for seed,n,p in [(7,36,5),(42,42,6)]:
        rng=np.random.default_rng(seed);x=rng.normal(size=(n,p));reg=np.column_stack([2*x[:,1]-x[:,3],-x[:,1]+3*x[:,3]])
        reg+=rng.normal(size=reg.shape)*.4;w=np.exp(rng.normal(size=n));w[::9]=0;v=np.exp(rng.normal(size=n))
        def case(name,kind,rank,k,storage=0,backward=0,weighted=0,callback=0,plan=0,nan=0,criterion=0,role=0,bootstrap=None,multi=False):
            target=(reg>0).astype(int) if kind in [1,3] else reg
            if multi:target=np.minimum(2,np.argsort(np.argsort(reg,axis=0),axis=0)*3//n)
            design=x.copy()
            if nan:design[::4,0]=np.nan
            score='neg_log_loss' if multi else 'roc_auc' if kind in [1,3] and weighted else 'neg_mean_squared_error' if weighted else 'auto'
            return dict(case=f'{seed}_{kind}_{name}',x=design,y=target[:,:k],kind=kind,storage=storage,backward=backward,mode=int(kind<2) if bootstrap is None else bootstrap,callback=callback,plan=plan,scoring=score,matrix=rank,weighted=weighted,role=role,w=w,v=v,nan_mode=nan,criterion_mode=criterion)
        for kind in range(4):
            for rank,k in [(0,1),(1,1),(1,2)]:
                for storage in range(3):
                    for backward in range(2):
                        for weighted in [0,3]:
                            yield case(f'base_{rank}_{k}_{storage}_{backward}_{weighted}',kind,rank,k,storage,backward,weighted)
                yield case(f'nan_{rank}_{k}',kind,rank,k,nan=1)
                for storage in [0,1]:yield case(f'callback_{rank}_{k}_{storage}',kind,rank,k,storage,weighted=3,callback=1,plan=1)
            for storage in [1,2]:yield case(f'sparse_nan_{storage}',kind,0,1,storage,nan=1)
            for rank,k in [(0,1),(1,2)]:yield case(f'bootstrap_{rank}',kind,rank,k,bootstrap=int(kind>=2))
            if kind in [0,2]:
                yield case('absolute_nan',kind,0,1,nan=1,criterion=1)
                for storage in range(3):yield case(f'absolute_{storage}',kind,0,1,storage,criterion=1,weighted=3)
            else:
                for storage in range(3):
                    for rank in [0,1]:yield case(f'multiclass_{storage}_{rank}',kind,rank,1,storage,weighted=3,multi=True)
        for kind in [0,1]:
            for rank,k in [(0,1),(1,2)]:
                for storage in [0,1]:yield case(f'pipeline_{rank}_{storage}',kind,rank,k,storage,role=1,weighted=1)


class WeightedCallback:
    def __init__(self,kind):self.kind=kind;self.calls=0
    def get_metadata_routing(self):
        request=MetadataRequest(owner='WeightedCallback');request.score.add_request(param='sample_weight',alias='score_weight');return request
    def __call__(self,model,x,y,sample_weight=None):
        self.calls+=1;prediction=model.predict(x)
        return accuracy_score(y,prediction,sample_weight=sample_weight) if self.kind in [1,3] else -mean_squared_error(y,prediction,sample_weight=sample_weight)

def source(c):
    n,p=c['x'].shape
    with config_context(enable_metadata_routing=True):
        cls=[RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier][c['kind']]
        params=dict(n_estimators=3,max_depth=3,random_state=7,max_features=1.,bootstrap=bool(c['mode']))
        if c['kind'] in [0,2] and c['criterion_mode']:params['criterion']='absolute_error'
        base=cls(**params)
        base.set_fit_request(sample_weight=bool(c['weighted']&1));base.set_score_request(sample_weight='score_weight' if c['scoring']=='auto' and c['weighted']&2 else False)
        callback=WeightedCallback(c['kind'])
        if c['callback']:scorer=callback
        elif c['scoring']=='auto':scorer=None
        else:scorer=get_scorer(c['scoring']).set_score_request(sample_weight='score_weight' if c['weighted']&2 else False)
        cv=3
        if c['plan']:
            folds=list(KFold(3).split(c['x']));cv=[folds[i] for i in [2,0,2,1]]
        model=SequentialFeatureSelector(base,n_features_to_select=2,direction='backward' if c['backward'] else 'forward',cv=cv,scoring=scorer)
        chain=Pipeline([('select',model)]) if c['role'] else model
        x=csr_matrix(c['x']) if c['storage']==1 else csc_matrix(c['x']) if c['storage']==2 else c['x']
        y=c['y'] if c['matrix'] else c['y'][:,0]
        params={}
        if c['weighted']&1:params['sample_weight']=c['w']
        if c['weighted']&2:params['score_weight']=c['v']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:

                if c['role']==1:
                    chain.fit(x,y,**params);transformed=chain.transform(x)
                else:transformed=chain.fit_transform(x,y,**params)
                transformed=transformed.toarray() if hasattr(transformed,'toarray') else transformed
                inverse=chain.inverse_transform(transformed)
                result=dict(accepted=True,count=int(model.n_features_to_select_),calls=callback.calls,mask=model.get_support().astype(int).tolist(),transformed=transformed.tolist(),inverse=inverse.tolist())
            except Exception as e:result=dict(accepted=False,error_type=type(e).__name__,message=str(e))
        result['warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
        return result

def write_input(c,path):
    n,p=c['x'].shape;k=c['y'].shape[1]
    with path.open('w') as f:
        f.write(' '.join(map(str,[n,p,k,c['kind'],c['storage'],c['backward'],c['mode'],c['callback'],c['plan'],c['matrix'],c['weighted'],c['role'],c['nan_mode'],c['criterion_mode']]))+'\n'+c['scoring']+'\n')
        np.savetxt(f,c['y'],fmt='%.17g');np.savetxt(f,c['x'],fmt='%.17g');np.savetxt(f,c['w'][None],fmt='%.17g');np.savetxt(f,c['v'][None],fmt='%.17g')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path);parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--reference-cache',type=Path);parser.add_argument('--source-only',action='store_true');args=parser.parse_args();assert args.source_only or args.executable;out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['feature_selection/_sequential.py','model_selection/_validation.py','metrics/_scorer.py','utils/_metadata_requests.py','ensemble/_forest.py','tree/_classes.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_sequential_forests_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},executable_sha256=sha(args.executable) if args.executable else None,cases=[],failures=[],matching_rejections=[])
    cached={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text())
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        assert old['status'] in ['passed','source_generated'];cached={c['case']:c for c in old['cases']}
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for i,c in enumerate(fixtures(),1):
        path=out/(c['case']+'.txt');write_input(c,path);h=sha(path)
        if cached:
            previous=cached[c['case']];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
        else:expected=source(c)
        (out/(c['case']+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n')
        if args.source_only:
            report['cases'].append(dict(case=c['case'],input_sha256=h,source=expected))
            if i%50==0:save();print(f'{i} Source cases',flush=True)
            continue
        output=out/(c['case']+'_actual.txt');proc=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
        (out/(c['case']+'_native.log')).write_text(proc.stdout+proc.stderr)
        item=dict(case=c['case'],input_sha256=h,source=expected,native_returncode=proc.returncode)
        if not expected['accepted']:
            if proc.returncode and 'fscikit-learn:' in proc.stderr+proc.stdout:report['matching_rejections'].append(c['case'])
            else:report['failures'].append(dict(case=c['case'],field='rejection',native=proc.stdout+proc.stderr))
        elif proc.returncode:
            report['failures'].append(dict(case=c['case'],field='native_execution',message=proc.stdout+proc.stderr))
        else:
            lines=output.read_text().splitlines();count,calls=map(int,lines[0].split());mask=list(map(int,lines[1].split()));n=len(c['x'])
            actual=dict(count=count,calls=calls,mask=mask,transformed=np.array([list(map(float,line.split())) for line in lines[2:2+n]]),inverse=np.array([list(map(float,line.split())) for line in lines[2+n:]]))
            item['actual_sha256']=sha(output)
            for field,value in actual.items():
                wanted=np.asarray(expected[field]);value=np.asarray(value)
                if value.shape!=wanted.shape or not np.allclose(value,wanted,rtol=0,atol=1.e-14,equal_nan=True):report['failures'].append(dict(case=c['case'],field=field))
        report['cases'].append(item)
        if i%50==0:save();print(f'{i} cases; {len(report["failures"])} differences',flush=True)
    report['status']='source_generated' if args.source_only else 'failed' if report['failures'] else 'passed';save()
    print(f'{len(report["cases"])} cases; {len(report["matching_rejections"])} matching rejections; {len(report["failures"])} differences',flush=True)
    if report['failures']:raise SystemExit(1)

if __name__=='__main__':main()
