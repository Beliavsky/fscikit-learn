"""Raw sklearn 1.6.1 dense discriminant classifier composition references."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(key,'1')
import numpy as np,scipy,sklearn
from scipy.sparse import csr_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.frozen import FrozenEstimator
from sklearn.ensemble import VotingClassifier,BaggingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE,SelectFromModel,SequentialFeatureSelector
from sklearn.base import clone
from compare_gp_calibration import estimator
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixtures():
    for mode in range(10):
        for seed in [7,42]:
            for k in [2,3]:
                for family in [30,31,32]:
                    for weighted in [0,1]:
                        for storage in [0,1]:
                            yield dict(case=f'{mode}_{seed}_{k}_{family}_{weighted}_{storage}',mode=mode,seed=seed,k=k,family=family,weighted=weighted,storage=storage,pattern=0)
    for pattern in [1,2]:
        for mode in [0,6,7,8]:
            for seed in [7,42]:
                for family in [30,31,32]:
                    yield dict(case=f'edge_{pattern}_{mode}_{seed}_{family}',mode=mode,seed=seed,k=3,family=family,weighted=0,storage=0,pattern=pattern)
def arrays(c):
    rng=np.random.RandomState(c['seed']);n=84 if c['mode']==5 else 42;d=4
    y=np.resize(np.array([-7,4,11])[:c['k']],n);x=rng.normal(size=(n,d));x[:,0]+=.6*np.searchsorted(np.unique(y),y)
    q=rng.normal(size=(7,d));q[:2]*=50;w=1+np.arange(n)%5*.2;w[0]=0
    if c['pattern']==1:y[:]=-7
    if c['pattern']==2:y[-1]=19
    return x,y,w,q
def encode(c):
    x,y,w,q=arrays(c);header=[len(x),x.shape[1],len(q),len(np.unique(y)),c['family'],c['mode'],c['weighted'],c['storage']]
    return ' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,w,q])
def source(c):
    x,y,w,q=arrays(c);base=estimator(c);stored=csr_matrix(x) if c['storage'] else x;query=csr_matrix(q) if c['storage'] else q
    mode=c['mode'];options={'sample_weight':w} if c['weighted'] else {};mask=np.ones(4,dtype=int);ranking=np.ones(4,dtype=int);importance=np.zeros(4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            model=base
            if mode in [1,2]:
                prefix=StandardScaler(with_mean=not c['storage']) if mode==1 else PCA(n_components=2,svd_solver='covariance_eigh')
                model=Pipeline([('transform',prefix),('clf',base)]);options={'clf__sample_weight':w} if c['weighted'] else {}
            if mode==3:
                base.fit(x,y);model=FrozenEstimator(base)
            if mode==4:model=VotingClassifier([('disc',base),('nb',GaussianNB())],voting='soft',weights=[2.,1.])
            if mode==5:model=BaggingClassifier(base,n_estimators=5,max_samples=.8,max_features=.75,random_state=17)
            if mode in [6,8]:model=RFE(base,n_features_to_select=2 if mode==6 else 4)
            if mode==7:model=SelectFromModel(base,threshold='mean')
            if mode==9:model=SequentialFeatureSelector(base,n_features_to_select=2,cv=3)
            model.fit(stored,y,**options)
            if mode in [6,7,8,9]:
                mask=model.get_support().astype(int)
                if mode in [6,8]:ranking=model.ranking_
            if mode==7:
                importance=np.linalg.norm(model.estimator_.coef_,ord=1,axis=0);model=model.estimator_
            if mode==9:
                model=clone(base).fit(x[:,mask==1],y);query=q[:,mask==1]
            pred=model.predict(query);p=model.predict_proba(query)
            d=model.decision_function(query).reshape((7,-1)) if hasattr(model,'decision_function') else np.zeros((7,0))
            lp=model.predict_log_proba(query) if hasattr(model,'predict_log_proba') else np.zeros((7,0))
            result=dict(accepted=True,classes=model.classes_.tolist(),prediction=pred.tolist(),proba=p.tolist(),decision=d.tolist(),log_proba=lp.tolist(),mask=mask.tolist(),ranking=ranking.tolist(),importance=importance.tolist())
        except Exception as error:result=dict(accepted=False,error_type=type(error).__name__,message=str(error))
    result['warnings']=[dict(category=item.category.__name__,message=str(item.message)) for item in caught]
    return result
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['gaussian_process/_gpc.py','ensemble/_bagging.py','ensemble/_voting.py','feature_selection/_from_model.py','feature_selection/_rfe.py','feature_selection/_sequential.py','pipeline.py','frozen/_frozen.py']]
    source_files.append(ROOT/'validation/compare_gp_calibration.py')
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_composition_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},cases=[],failures=[],matching_rejections=[])
    if args.executable:report['executable_sha256']=sha(args.executable)
    cache={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text());assert old['status'] in ['passed','source_generated']
        for key in ['sklearn','numpy','scipy','generator_sha256','driver_sha256','source_hashes']:assert old[key]==report[key],key
        cache={c['case']:c for c in old['cases']}
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save();rows=[]
    for i,c in enumerate(fixtures(),1):
        data=encode(c);path=out/(c['case']+'.txt');path.write_text('1\n'+data);h=sha(path)
        if cache:
            previous=cache[c['case']];assert previous['input_sha256']==h,'cache input mismatch';expected=previous['source']
        else:expected=source(c)
        (out/(c['case']+'_source.json')).write_text(json.dumps(expected,indent=2)+'\n');rows.append((c,path,h,expected,data))
        if i%100==0:print(i,'Source composition cases prepared',flush=True)
    if args.source_only:
        report['cases']=[dict(case=c['case'],input_sha256=h,source=expected) for c,path,h,expected,data in rows];report['status']='source_generated';save();return
    accepted=[r for r in rows if r[3]['accepted']];batch=out/'accepted_batch.txt';output=out/'accepted_batch_actual.txt';batch.write_text(str(len(accepted))+'\n'+''.join(r[4] for r in accepted))
    process=subprocess.run([str(args.executable),str(batch),str(output)],capture_output=True,text=True);(out/'accepted_batch_native.log').write_text(process.stdout+process.stderr);outputs={}
    if process.returncode==0:
        lines=iter(output.read_text().splitlines())
        for i,row in enumerate(accepted,1):
            block=[next(lines) for _ in range(9)];assert int(block[0].split()[0])==i;outputs[row[0]['case']]='\n'.join(block)+'\n'
        assert list(lines)==[]
    for i,(c,path,h,expected,data) in enumerate(rows,1):
        output=out/(c['case']+'_actual.txt')
        if c['case'] in outputs:output.write_text(outputs[c['case']]);native=process
        else:native=subprocess.run([str(args.executable),str(path),str(output)],capture_output=True,text=True)
        (out/(c['case']+'_native.log')).write_text(native.stdout+native.stderr)
        item=dict(case=c['case'],input_sha256=h,source=expected,native_returncode=native.returncode)
        if not expected['accepted']:
            if native.returncode and 'fscikit-learn:' in native.stdout+native.stderr:report['matching_rejections'].append(c['case'])
            else:report['failures'].append(dict(case=c['case'],field='rejection',message=native.stdout+native.stderr))
        elif native.returncode:report['failures'].append(dict(case=c['case'],field='native_execution',message=native.stdout+native.stderr))
        else:
            lines=output.read_text().splitlines();identity,k,channels,logcols=map(int,lines[0].split())
            actual=dict(classes=list(map(int,lines[1].split())),prediction=np.fromstring(lines[2],sep=' ').tolist(),proba=np.fromstring(lines[3],sep=' ').reshape((7,k),order='F').tolist(),decision=np.fromstring(lines[4],sep=' ').reshape((7,channels),order='F').tolist(),log_proba=np.fromstring(lines[5],sep=' ').reshape((7,logcols),order='F').tolist(),mask=list(map(int,lines[6].split())),ranking=list(map(int,lines[7].split())),importance=np.fromstring(lines[8],sep=' ').tolist())
            for field,value in actual.items():
                good=value==expected[field] if field in ['classes','prediction','mask','ranking'] else np.allclose(value,expected[field],atol=2.e-7,rtol=2.e-7,equal_nan=True)
                if not good:report['failures'].append(dict(case=c['case'],field=field))
            item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if i%100==0:save();print(i,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else 'passed';save();print(len(rows),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
