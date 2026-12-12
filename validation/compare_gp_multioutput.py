"""Raw sklearn 1.6.1 Gaussian-process multioutput and chain references."""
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
    def add(mode,seed,t,family,weighted=0,storage=0,plan=0,ordering=0,pattern=0,method=0,wantprob=0):
        rows.append(dict(case=str(len(rows)+1),mode=mode,seed=seed,t=t,family=family,weighted=weighted,storage=storage,plan=plan,ordering=ordering,pattern=pattern,method=method,wantprob=wantprob))
    for mode in range(4):
        families=[0,1,2] if mode<2 else [3,4,5]
        for seed in [7,42]:
            for t in [1,3]:
                for family in families:
                    for pattern in [0,1]:
                        for plan in ([0,1,2] if mode%2 else [0]):
                            for ordering in ([0,1,2] if mode%2 else [0]):
                                for method in ([0,1,2] if mode==3 else [0]):
                                    for probability in ([0,1] if mode==2 else [int(mode==3)]):
                                        add(mode,seed,t,family,plan=plan,ordering=ordering,pattern=pattern,method=method,wantprob=probability)
        for family in families:
            for weighted,storage in [(1,0),(0,1),(1,1)]:
                for plan in ([0,1] if mode%2 else [0]):
                    for method in ([0,1] if mode==3 else [0]):
                        for pattern in ([0,1] if mode%2==0 else [0]):
                            for probability in ([0,1] if mode==2 else [int(mode==3)]):
                                add(mode,7,3,family,weighted,storage,plan,pattern=pattern,method=method,wantprob=probability)
    for family in [3,4,5]:
        for seed in [7,42]:
            for method in [3,4]:add(3,seed,3,family,method=method,wantprob=1)
        for mode in [2,3]:add(mode,7,3,family,pattern=2,wantprob=1)
    return rows

def arrays(c):
    rng=np.random.RandomState(c['seed']);n=36;f=3;t=c['t'];m=7
    x=rng.normal(size=(n,f));q=rng.normal(size=(m,f));w=1+np.arange(n)%5*.2
    def targets(values):
        if c['mode']<2:
            y=np.column_stack([np.sin(values[:,0])+.3*values[:,1],values[:,1]-.2*values[:,2],np.full(len(values),7.)])
            if c['pattern']:y[:,:2]=9.3+2.7*y[:,:2]
        else:
            ids=np.arange(len(values));y=np.column_stack([ids%2,(ids//2)%2,(ids//3)%2])
            if c['pattern']==1:
                y=y*np.array([9,5,7])+np.array([-7,1,-3])
                if c['mode']==2:y[:,1]=np.array([-3,4,19])[ids%3]
            if c['pattern']==2:y[:,1]=0
        return y[:,:t]
    return x,q,targets(x),targets(q),w

def encode(c):
    x,q,y,truth,w=arrays(c)
    header=[len(x),x.shape[1],len(q),c['t'],c['mode'],c['family'],c['weighted'],c['storage'],c['plan'],c['ordering'],c['method'],c['wantprob'],c['pattern']]
    return ' '.join(map(str,header))+'\n'+''.join(' '.join(format(v,'.17g') for v in a.ravel(order='F'))+'\n' for a in [x,q,y,truth,w])

def estimator(c,n):
    from sklearn.gaussian_process import GaussianProcessRegressor,GaussianProcessClassifier
    from sklearn.gaussian_process.kernels import ConstantKernel,RBF
    family=c['family'];options=dict(optimizer=None)
    if family<3:
        options['alpha']=.1
        if family==1:options.update(normalize_y=True,kernel=ConstantKernel(1.4,'fixed')*RBF(.7,'fixed'))
        if family==2:options['alpha']=.04+.01*(np.arange(1,n+1)%4)
        return GaussianProcessRegressor(**options)
    if family==4:options.update(kernel=ConstantKernel(1.4,'fixed')*RBF(.7,'fixed'),warm_start=True,max_iter_predict=35)
    if family==5:options['multi_class']='one_vs_one'
    return GaussianProcessClassifier(**options)

def source(c):
    from sklearn.multioutput import MultiOutputRegressor,MultiOutputClassifier,RegressorChain,ClassifierChain
    x,q,y,truth,w=arrays(c);mode=c['mode'];t=c['t'];base=estimator(c,len(x))
    stored=csr_matrix(x) if c['storage'] else x;query=csr_matrix(q) if c['storage'] else q
    options={'sample_weight':w} if c['weighted'] else {};order=np.arange(t);counts=np.zeros(t,dtype=int);classes=[];chosen=0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            base.fit(x,y[:,0]);before=base.predict(q) if mode<2 else base.predict_proba(q)
            chain_options=dict(random_state=17)
            if c['ordering']==1:chain_options['order']=list(range(t-1,-1,-1))
            if c['ordering']==2:chain_options['order']='random'
            if c['plan']==1:chain_options['cv']=3
            if c['plan']==2:
                ids=np.arange(len(x));folds=[]
                for k in range(3):
                    train=ids[ids%3!=k];test=ids[ids%3==k];folds.append((np.r_[train[::-1],train[:2]],test[::-1]))
                chain_options['cv']=folds
            if mode==0:model=MultiOutputRegressor(base)
            if mode==1:model=RegressorChain(base,**chain_options)
            if mode==2:model=MultiOutputClassifier(base)
            if mode==3:
                method=['predict','predict_proba',['decision_function','predict_log_proba','predict_proba','predict'],'decision_function','predict_log_proba'][c['method']]
                model=ClassifierChain(base,chain_method=method,**chain_options)
            model.fit(stored,y,**options);prediction=model.predict(query);p=np.empty((len(q),0))
            if c['wantprob']:
                probabilities=model.predict_proba(query)
                p=np.concatenate(probabilities,axis=1) if mode==2 else probabilities
            if mode%2:order=model.order_
            if mode>=2:
                counts=np.array([len(labels) for labels in model.classes_]);classes=np.concatenate(model.classes_).tolist()
            if mode==3:chosen=1 if model.chain_method_=='predict' else 2
            after=base.predict(q) if mode<2 else base.predict_proba(q)
            result=dict(accepted=True,prediction=prediction.tolist(),proba=p.tolist(),order=(np.array(order)+1).tolist(),widths=[head.n_features_in_ for head in model.estimators_],counts=counts.tolist(),classes=classes,score=float(model.score(query,truth)) if mode<2 or c['pattern']==0 else 0.,method=chosen,prototype_unchanged=bool(np.array_equal(before,after)))
        except Exception as error:result=dict(accepted=False,error_type=type(error).__name__,message=str(error))
    result['warnings']=[dict(category=item.category.__name__,message=str(item.message)) for item in caught]
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path);ap.add_argument('--source-only',action='store_true');ap.add_argument('--reference-cache',type=Path);ap.add_argument('--results-dir',type=Path,required=True);args=ap.parse_args();assert args.source_only or args.executable
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    source_files=[Path(sklearn.__file__).parent/p for p in ['multioutput.py','gaussian_process/_gpr.py','gaussian_process/_gpc.py','gaussian_process/kernels.py','model_selection/_validation.py','metrics/_regression.py','metrics/_classification.py','base.py']]
    report=dict(status='running',sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,generator_sha256=sha(__file__),driver_sha256=sha(ROOT/'app/reference_gp_multioutput_driver.f90'),source_hashes={str(p):sha(p) for p in source_files},cases=[],failures=[],matching_rejections=[])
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
            block=[next(lines) for _ in range(10)];assert int(block[0].split()[0])==i;outputs[row[0]['case']]='\n'.join(block)+'\n'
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
            lines=output.read_text().splitlines();assert len(lines)==10
            identity,t,columns=map(int,lines[0].split())
            actual=dict(prediction=np.fromstring(lines[1],sep=' ').reshape((7,t),order='F').tolist(),proba=np.fromstring(lines[2],sep=' ').reshape((7,columns),order='F').tolist(),order=list(map(int,lines[3].split())),widths=list(map(int,lines[4].split())),counts=list(map(int,lines[5].split())),classes=list(map(int,lines[6].split())),score=float(lines[7]),method=int(lines[8]),prototype_unchanged=bool(int(lines[9])))
            for field,value in actual.items():
                good=value==expected[field] if field in ['order','widths','counts','classes','method','prototype_unchanged'] or (field=='prediction' and c['mode']>=2) else np.allclose(value,expected[field],atol=2.e-7,rtol=2.e-7,equal_nan=True)
                if not good:report['failures'].append(dict(case=c['case'],field=field))
            item['actual_sha256']=sha(output)
        report['cases'].append(item)
        if i%100==0:save();print(i,'cases;',len(report['failures']),'differences',flush=True)
    report['status']='failed' if report['failures'] else 'passed';save();print(len(rows),'cases;',len(report['matching_rejections']),'matching rejections;',len(report['failures']),'differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
