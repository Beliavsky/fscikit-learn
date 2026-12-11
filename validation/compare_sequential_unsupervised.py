"""Raw sklearn 1.6.1 target-optional sequential-selection reference corpus."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','LOKY_MAX_CPU_COUNT']:os.environ.setdefault(name,'1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix
from sklearn import config_context
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.cluster import KMeans,MiniBatchKMeans,BisectingKMeans
from sklearn.mixture import GaussianMixture,BayesianGaussianMixture
from sklearn.neighbors import KernelDensity
from sklearn.decomposition import PCA,FactorAnalysis
from sklearn.covariance import EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,GraphicalLasso,GraphicalLassoCV,MinCovDet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import get_scorer
from sklearn.utils.metadata_routing import MetadataRequest
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ROOT=Path(__file__).resolve().parents[1]

def fixtures():
    for seed,n,p in [(7,36,5),(42,42,6)]:
        rng=np.random.default_rng(seed);x=rng.normal(size=(n,p))*np.linspace(.3,2.4,p)
        y=np.column_stack([(x[:,0]>0).astype(int),(x[:,1]>0).astype(int)])
        w=np.exp(rng.normal(size=n));w[::9]=0;v=np.exp(rng.normal(size=n))
        def case(name,kind,storage=0,backward=0,mode=0,target=0,score=0,weights=0,plan=0,role=0,pretrained=0):
            target_data=y.copy().astype(float)
            if target==4:target_data[::7,:]=np.nan
            return dict(case=f'{seed}_{kind}_{name}',x=x,y=target_data,w=w,v=v,kind=kind,storage=storage,backward=backward,mode=mode,target=target,score=score,weights=weights,plan=plan,role=role,pretrained=pretrained)
        for kind in range(16):
            for storage in range(3):
                for backward in range(2):yield case(f'base_{storage}_{backward}',kind,storage,backward)
            for target in [1,2,3,4,5]:yield case(f'target_{target}',kind,target=target)
            for score in [2,3]:yield case(f'missing_target_{score}',kind,score=score)
            for storage in [0,1]:yield case(f'callback_{storage}',kind,storage,score=1,weights=2,plan=1)
        for kind in range(5):
            for storage in range(3):
                for score in [2,3]:yield case(f'named_{storage}_{score}',kind,storage,target=1,score=score)
        for kind in range(3):
            for storage in range(3):
                for backward in range(2):
                    for weights in [1,2,3]:yield case(f'weight_{storage}_{backward}_{weights}',kind,storage,backward,weights=weights)
        for backward in range(2):yield case(f'density_weight_{backward}',5,backward=backward,weights=1)
        yield case('pca_weight',6,weights=1)
        for kind in [3,4,5,6,8,14,15]:
            for backward in range(2):yield case(f'pretrained_{backward}',kind,backward=backward,pretrained=1)
        for kind in [0,3,6,8]:
            for mode in [1,2,3,4]:
                for backward in range(2):yield case(f'mode_{mode}_{backward}',kind,backward=backward,mode=mode)
            for storage in [0,1]:yield case(f'pipeline_{storage}',kind,storage,role=1)

def estimator(kind):
    return [lambda:KMeans(2,n_init=1,random_state=7,max_iter=30),
      lambda:MiniBatchKMeans(2,n_init=1,random_state=7,max_iter=10,batch_size=12,init_size=18,reassignment_ratio=0),
      lambda:BisectingKMeans(2,n_init=1,random_state=7,max_iter=30),
      lambda:GaussianMixture(2,covariance_type='diag',random_state=7,max_iter=30,warm_start=True),
      lambda:BayesianGaussianMixture(n_components=2,covariance_type='diag',random_state=7,max_iter=30,warm_start=True),
      lambda:KernelDensity(bandwidth=.8),lambda:PCA(svd_solver='full'),
      lambda:FactorAnalysis(1,svd_method='lapack',max_iter=30),EmpiricalCovariance,ShrunkCovariance,LedoitWolf,OAS,
      lambda:GraphicalLasso(alpha=.1,max_iter=30),lambda:GraphicalLassoCV(alphas=[.1,.3],cv=2,max_iter=30),
      lambda:MinCovDet(random_state=7),lambda:Pipeline([('scale',StandardScaler()),('cluster',KMeans(2,n_init=1,random_state=7,max_iter=30))])][kind]()

class Callback:
    def __init__(self,weighted):self.calls=0;self.weighted=weighted
    def get_metadata_routing(self):
        request=MetadataRequest(owner='Callback');request.score.add_request(param='sample_weight',alias='score_weight' if self.weighted else False);return request
    def __call__(self,model,x,y=None,sample_weight=None):
        self.calls+=1;data=x.toarray() if hasattr(x,'toarray') else np.asarray(x)
        return -np.average(np.sum(data*data,axis=1),weights=sample_weight)

def source(c):
    with config_context(enable_metadata_routing=True):
        base=estimator(c['kind']);callback=Callback(bool(c['weights']&2))
        if hasattr(base,'set_fit_request'):base.set_fit_request(sample_weight=bool(c['weights']&1))
        if hasattr(base,'set_score_request'):base.set_score_request(sample_weight='score_weight' if c['score']==0 and c['weights']&2 else False)
        score={0:None,1:callback,2:get_scorer('neg_mean_squared_error'),3:get_scorer('adjusted_rand_score'),4:get_scorer('neg_log_loss')}[c['score']]
        if c['score']>=2:score.set_score_request(sample_weight='score_weight' if c['weights']&2 else False)
        cv=3
        if c['plan']:
            folds=list(KFold(3).split(c['x']));cv=[folds[i] for i in [2,0,2,1]]
        target=2 if c['mode']==0 else 'auto' if c['mode'] in [1,3] else .6 if c['mode']==2 else 1.
        model=SequentialFeatureSelector(base,n_features_to_select=target,direction='backward' if c['backward'] else 'forward',cv=cv,scoring=score,tol=.01 if c['mode']==3 else None)
        chain=Pipeline([('select',model)]) if c['role'] else model
        x=csr_matrix(c['x']) if c['storage']==1 else csc_matrix(c['x']) if c['storage']==2 else c['x']
        target_data=None if c['target']==0 else c['y'][:,0] if c['target']==1 else c['y'][:,:1] if c['target']==2 else c['y'][:,:0] if c['target']==5 else c['y']
        params={}
        if c['weights']&1:params['sample_weight']=c['w']
        if c['weights']&2:params['score_weight']=c['v']
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                if c['pretrained']:base.fit(c['x'])
                transformed=chain.fit_transform(x,target_data,**params);transformed=transformed.toarray() if hasattr(transformed,'toarray') else transformed
                inverse=chain.inverse_transform(transformed)
                result=dict(accepted=True,count=int(model.n_features_to_select_),calls=callback.calls,mask=model.get_support().astype(int).tolist(),transformed=transformed.tolist(),inverse=inverse.tolist())
            except Exception as e:result=dict(accepted=False,error_type=type(e).__name__,message=str(e))
        result['warnings']=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
        return result

def write_input(c,path):
    n,p=c['x'].shape
    with path.open('w') as f:
        f.write(' '.join(map(str,[n,p,c['kind'],c['storage'],c['backward'],c['mode'],c['target'],c['score'],c['weights'],c['plan'],c['role'],c['pretrained']]))+'\n')
        np.savetxt(f,c['x'],fmt='%.17g');np.savetxt(f,c['y'],fmt='%.17g');np.savetxt(f,c['w'][None],fmt='%.17g');np.savetxt(f,c['v'][None],fmt='%.17g')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path);parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--reference-cache',type=Path);parser.add_argument('--source-only',action='store_true');args=parser.parse_args();assert args.source_only or args.executable;out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['feature_selection/_sequential.py','model_selection/_validation.py','metrics/_scorer.py','utils/_metadata_requests.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_sequential_unsupervised_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},executable_sha256=sha(args.executable) if args.executable else None,cases=[],failures=[],matching_rejections=[])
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
