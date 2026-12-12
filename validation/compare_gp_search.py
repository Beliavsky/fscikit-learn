"""Raw sklearn 1.6.1 Gaussian-process parameter search references."""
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
    rows=[]
    for seed in [7,42]:
        for family in [0,1]:
            for k in ([2] if family==0 else [2,3]):
                for kind in range(8):
                    for algorithm in [0,1]:
                        for scoring in [0,1]:rows.append(dict(case=str(len(rows)+1),seed=seed,family=family,k=k,kind=kind,algorithm=algorithm,scoring=scoring))
    return rows

def arrays(c):
    rng=np.random.RandomState(c['seed']);x=rng.normal(size=(30,3));q=rng.normal(size=(7,3))
    y=np.sin(x[:,0])+.3*x[:,1]-.2*x[:,2]**2 if c['family']==0 else np.resize(np.array([-7,4,11])[:c['k']],len(x))
    return x,y,q

def encode(c):
    x,y,q=arrays(c);header=[len(x),x.shape[1],len(q),c['family'],c['kind'],c['algorithm'],c['scoring']]
    return ' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,y,q])

def source(c):
    from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import RBF,Matern,ConstantKernel as C,WhiteKernel as W,RationalQuadratic as RQ,ExpSineSquared as E,DotProduct as D
    from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
    kind=c['kind'];family=c['family'];kernel=RBF(.8,'fixed')
    if kind in [1,6]:kernel=C(1.2)*RBF(.8)
    if kind==4:kernel=((RQ(.7,.8,'fixed','fixed')*E(.9,1.2,'fixed','fixed')+D(.5,'fixed'))+W(.02,'fixed'))**2
    if kind==5:kernel=Matern(.8,'fixed',nu=1.5)
    if kind==7:kernel=C(1.9,'fixed')*RBF(.6,'fixed')
    options=dict(kernel=kernel,optimizer=None)
    base=GaussianProcessRegressor(alpha=.1,**options) if family==0 else GaussianProcessClassifier(**options)
    x,y,q=arrays(c);stored=base;prefix=''
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            base.fit(x,y);before=base.predict(q) if family==0 else base.predict_proba(q)
            if kind==2:stored=Pipeline([('scale',StandardScaler()),('gp',base)]);prefix='gp__'
            if kind in [0,2,7]:
                choices=[RBF(.4,'fixed'),Matern(.8,'fixed',nu=1.5),C(1.2,'fixed')*RBF(1.1,'fixed')+W(.03,'fixed')] if kind==0 else ([RBF(.8,'fixed'),Matern(.8,'fixed',nu=1.5)] if kind==2 else [None,RBF(.8,'fixed')])
                grid={prefix+'kernel':choices}
                if kind==2:grid[prefix+'kernel__length_scale']=[.4,1.2]
                elif family==0:grid['alpha']=[.01,.1]
                else:grid['max_iter_predict']=[3,35]
                grid[prefix+('normalize_y' if family==0 else 'warm_start')]=[False,True]
            elif kind==1:grid={'kernel__k1__constant_value':[1.,2.],'kernel__k2__length_scale':[.4,1.2]}
            elif kind==3:
                grid={'optimizer':[None,'fmin_l_bfgs_b'],'n_restarts_optimizer':[0,1]}
                if family==0:grid.update(n_targets=[None,1],random_state=[7,17])
                else:grid.update(multi_class=['one_vs_rest','one_vs_one'],max_iter_predict=[3,35])
            elif kind==4:
                grid=[{'kernel__kernel__k1__k1__k1__alpha':[.5,1.5]},{'kernel__kernel__k1__k1__k2__periodicity':[.7,1.3]},{'kernel__kernel__k1__k2__sigma_0':[.1,.8]},{'kernel__kernel__k2__noise_level':[.01,.1]},{'kernel__exponent':[1.,2.]}]
            elif kind==5:grid={'kernel__nu':[.5,1.5,2.5]}
            else:grid={'kernel__k2__length_scale':[np.array([.4,.7,1.1]),np.array([.8,1.2,.9]),.6]}
            score=('neg_mean_squared_error' if family==0 else 'neg_log_loss') if c['scoring'] else None
            if c['algorithm']:model=RandomizedSearchCV(stored,grid,n_iter=4,random_state=17,cv=3,scoring=score,error_score='raise',return_train_score=True)
            else:model=GridSearchCV(stored,grid,cv=3,scoring=score,error_score='raise',return_train_score=True)
            model.fit(x,y);result=model.cv_results_;best=model.best_estimator_
            gp=best.named_steps['gp'] if kind==2 else best
            proba=np.empty((len(q),0))
            if family and not (gp.multi_class=='one_vs_one' and len(gp.classes_)>2):proba=model.predict_proba(q)
            if family:
                binary=gp.base_estimator_
                if hasattr(binary,'estimators_'):binary=binary.estimators_[0]
                fitted=binary.kernel_
            else:fitted=gp.kernel_
            after=base.predict(q) if family==0 else base.predict_proba(q)
            output=dict(accepted=True,mean_test=result['mean_test_score'].tolist(),std_test=result['std_test_score'].tolist(),rank=result['rank_test_score'].tolist(),split_test=np.column_stack([result[f'split{i}_test_score'] for i in range(3)]).tolist(),mean_train=result['mean_train_score'].tolist(),std_train=result['std_train_score'].tolist(),split_train=np.column_stack([result[f'split{i}_train_score'] for i in range(3)]).tolist(),best_index=int(model.best_index_)+1,best_score=float(model.best_score_),prediction=model.predict(q).tolist(),proba=proba.tolist(),kernel=fitted(q).tolist(),prototype_unchanged=bool(np.array_equal(before,after)),features=int(model.n_features_in_))
        except Exception as error:output=dict(accepted=False,error_type=type(error).__name__,message=str(error))
    output['warnings']=[dict(category=item.category.__name__,message=str(item.message)) for item in caught]
    return output

def rank_certificate(c,actual,expected,field):
    if c['family']!=1 or c['scoring']!=1 or field not in ['rank','best_index']:return None
    a=np.array(actual['mean_test']);b=np.array(expected['mean_test']);bound=1.e-12*max(1.,float(np.max(np.abs(b))))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.max(np.abs(a-b))<=bound):return None
    own=[1+int(np.count_nonzero(a>value)) for value in a]
    if actual['rank']!=own or actual['best_index']!=int(np.argmax(a))+1:return None
    if actual['best_score']!=a[actual['best_index']-1]:return None
    for i,value in enumerate(b):
        low=1+int(np.count_nonzero(b>value+bound))
        high=1+sum(j!=i and v>value-bound for j,v in enumerate(b))
        if not low<=actual['rank'][i]<=high:return None
    regret=float(np.max(b)-b[actual['best_index']-1])
    if regret>bound or actual['prediction']!=expected['prediction']:return None
    kernel_error=float(np.max(np.abs(np.array(actual['kernel'])-expected['kernel'])))
    kernel_scale=max(1.,float(np.max(np.abs(expected['kernel']))))
    if kernel_error>1.e-12*kernel_scale:return None
    probability_error=float(np.max(np.abs(np.array(actual['proba'])-expected['proba']),initial=0.))
    if probability_error>1.e-11:return None
    return dict(case=c['case'],field=field,absolute_score_envelope=bound,max_score_error=float(np.max(np.abs(a-b))),source_score_regret=regret,native_best_index=actual['best_index'],source_best_index=expected['best_index'],native_ranks=actual['rank'],source_ranks=expected['rank'],refit_kernel_max_error=kernel_error,refit_probability_max_error=probability_error,predictions_identical=True,native_ranks_verified_from_raw_scores=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['model_selection/_search.py','model_selection/_validation.py','gaussian_process/_gpr.py','gaussian_process/_gpc.py','gaussian_process/kernels.py','metrics/_regression.py','metrics/_classification.py','base.py','pipeline.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_search_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},cases=[],failures=[],matching_rejections=[],roundoff_rank_certificates=[])
    if args.executable:report['executable_sha256']=sha(args.executable)
    cache={}
    if args.reference_cache:
        old=json.loads(args.reference_cache.read_text());assert old['status'] in ['passed','passed_with_rank_ties','source_generated']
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
            block=[next(lines) for _ in range(14)];assert int(block[0].split()[0])==i;outputs[row[0]['case']]='\n'.join(block)+'\n'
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
            lines=output.read_text().splitlines();assert len(lines)==14
            identity,nc,nf,columns=map(int,lines[0].split());best=lines[8].split()
            vector=lambda i:np.fromstring(lines[i],sep=' ').tolist()
            actual=dict(mean_test=vector(1),std_test=vector(2),rank=list(map(int,lines[3].split())),split_test=np.array(vector(4)).reshape((nc,nf),order='F').tolist(),mean_train=vector(5),std_train=vector(6),split_train=np.array(vector(7)).reshape((nc,nf),order='F').tolist(),best_index=int(best[0]),best_score=float(best[1]),prediction=vector(9),proba=np.array(vector(10)).reshape((7,columns),order='F').tolist(),kernel=np.array(vector(11)).reshape((7,7),order='F').tolist(),prototype_unchanged=bool(int(lines[12])),features=int(lines[13]))
            for field,value in actual.items():
                good=value==expected[field] if field in ['rank','best_index','features','prototype_unchanged'] or (field=='prediction' and c['family']==1) else np.allclose(value,expected[field],atol=3.e-6,rtol=3.e-6,equal_nan=True)
                if not good:
                    certificate=rank_certificate(c,actual,expected,field)
                    if certificate:report['roundoff_rank_certificates'].append(certificate)
                    else:report['failures'].append(dict(case=c['case'],field=field))
            item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if i%100==0:save();print(i,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else ('passed_with_rank_ties' if report['roundoff_rank_certificates'] else 'passed');save();print(len(rows),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
