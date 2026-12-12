"""Raw sklearn 1.6.1 Gaussian-process regression composition references."""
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
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fixtures():
    for mode in range(7):
        for seed in [7,42]:
            for family in [40,41,42]:
                for weighted in [0,1]:
                    for storage in [0,1]:
                        for pattern in [0,1]:
                            yield dict(case=f'{mode}_{seed}_{family}_{weighted}_{storage}_{pattern}',mode=mode,seed=seed,family=family,weighted=weighted,storage=storage,pattern=pattern)

def arrays(c):
    rng=np.random.RandomState(c['seed']);n=30;d=4
    x=rng.normal(size=(n,d));y=np.sin(x[:,0])+.3*x[:,1]-.2*x[:,2]**2
    if c['pattern']:y=9.3+2.7*y
    q=rng.normal(size=(7,d));q[:2]*=10;w=1+np.arange(n)%5*.2
    return x,y,w,q

def encode(c):
    x,y,w,q=arrays(c);header=[len(x),x.shape[1],len(q),c['family'],c['mode'],c['weighted'],c['storage']]
    return ' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,w,q])

def source(c):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel,RBF,WhiteKernel
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import VotingRegressor,BaggingRegressor
    x,y,w,q=arrays(c);options=dict(optimizer=None)
    if c['family']==41:options.update(kernel=ConstantKernel(1.4,'fixed')*RBF(.7,'fixed'),alpha=.1,normalize_y=True)
    if c['family']==42:options.update(kernel=ConstantKernel(1.2,'fixed')*RBF(.9,'fixed')+WhiteKernel(.05,'fixed'),alpha=.03+.01*(np.arange(1,len(x)+1)%4))
    base=GaussianProcessRegressor(**options);model=base
    stored=csr_matrix(x) if c['storage'] else x;query=csr_matrix(q) if c['storage'] else q
    mode=c['mode'];fit_options={'sample_weight':w} if c['weighted'] else {};mask=np.ones(4,dtype=int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            if mode in [1,2]:
                prefix=StandardScaler(with_mean=not c['storage']) if mode==1 else PCA(n_components=2,svd_solver='covariance_eigh')
                model=Pipeline([('transform',prefix),('gp',base)]);fit_options={'gp__sample_weight':w} if c['weighted'] else {}
            if mode==3:
                base.fit(x,y);model=FrozenEstimator(base)
            if mode==4:model=VotingRegressor([('gp',base),('dummy',DummyRegressor())],weights=[2.,1.])
            if mode==5:model=BaggingRegressor(base,n_estimators=5,max_samples=.8,max_features=.75,bootstrap=False,random_state=17)
            if mode==6:model=SequentialFeatureSelector(base,n_features_to_select=2,cv=3)
            model.fit(stored,y,**fit_options)
            if mode==6:
                mask=model.get_support().astype(int);model=clone(base).fit(x[:,mask==1],y);query=q[:,mask==1]
            result=dict(accepted=True,prediction=model.predict(query).tolist(),mask=mask.tolist())
        except Exception as error:result=dict(accepted=False,error_type=type(error).__name__,message=str(error))
    result['warnings']=[dict(category=item.category.__name__,message=str(item.message)) for item in caught]
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['gaussian_process/_gpr.py','gaussian_process/kernels.py','ensemble/_bagging.py','ensemble/_voting.py','feature_selection/_sequential.py','pipeline.py','frozen/_frozen.py','base.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_regression_composition_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},cases=[],failures=[],matching_rejections=[])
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
            block=[next(lines) for _ in range(3)];assert int(block[0].split()[0])==i;outputs[row[0]['case']]='\n'.join(block)+'\n'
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
            lines=output.read_text().splitlines();assert len(lines)==3
            actual=dict(prediction=np.fromstring(lines[1],sep=' ').tolist(),mask=list(map(int,lines[2].split())))
            for field,value in actual.items():
                good=value==expected[field] if field=='mask' else np.allclose(value,expected[field],atol=2.e-7,rtol=2.e-7,equal_nan=True)
                if not good:report['failures'].append(dict(case=c['case'],field=field))
            item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if i%100==0:save();print(i,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else 'passed';save();print(len(rows),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
