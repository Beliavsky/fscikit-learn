"""Configured sequential selectors in sklearn 1.6.1 Pipeline and GridSearchCV."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,issparse
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def build(task,nested,only,backward,count):
    base=Ridge(alpha=.7,solver='lsqr',tol=1.e-10,max_iter=1000)if task==0 else LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500)
    select=SequentialFeatureSelector(base,n_features_to_select=count,direction='backward'if backward else'forward',cv=3)
    first=Pipeline([('select',select)])if nested else select
    steps=[('inner'if nested else'select',first)]
    if not only:steps.append(('tail',Ridge(alpha=.3,solver='lsqr',tol=1.e-10,max_iter=1000)if task==0 else LogisticRegression(C=1.2,solver='lbfgs',tol=1.e-10,max_iter=500)))
    return Pipeline(steps)
def support(model):
    first=model.steps[0][1]
    return support(first)if isinstance(first,Pipeline)else first.get_support()
def dense(x):return x.toarray()if issparse(x)else np.asarray(x)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--results-dir',type=Path,required=True);ap.add_argument('--reference-cache',type=Path)
    args=ap.parse_args();out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    report={'status':'running','sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__,
      'oracle_policy':'raw_sklearn','executable_sha256':sha(args.executable),'cases':[],'failures':[],'source_calls':0,'cache_hits':0}
    cache={}
    if args.reference_cache:
      prior=json.loads(args.reference_cache.read_text());assert prior['status']=='passed'and prior['oracle_policy']=='raw_sklearn'
      assert(prior['sklearn'],prior['numpy'],prior['scipy'])==(sklearn.__version__,np.__version__,scipy.__version__)
      cache={c['case']:c for c in prior['cases']};report['reference_cache_sha256']=sha(args.reference_cache)
    for seed,n,p in [(7,36,5),(42,45,6)]:
      rng=np.random.default_rng(seed);x=rng.normal(size=(n,p))*np.linspace(.7,1.4,p);z=rng.normal(size=(9,p))
      signal=2.3*x[:,1]-1.7*x[:,3];query_signal=2.3*z[:,1]-1.7*z[:,3]
      regression=signal+rng.normal(size=n)*.25;query_regression=query_signal+rng.normal(size=len(z))*.25
      w=rng.uniform(.3,2,n);w[:3]=0
      for task in [0,2,3]:
        if task==0:y,truth=regression,query_regression
        else:
          cuts=np.quantile(signal,np.arange(1,task)/task);y=np.digitize(signal,cuts);truth=np.digitize(query_signal,cuts)
        variants=[(s,ne,o,b,0)for s in[0,1]for ne in[0,1]for o in[0,1]for b in[0,1]]
        variants += [(0,ne,0,0,1)for ne in[0,1]]
        for storage,nested,only,backward,searching in variants:
          key=f'{seed}_{task}_{storage}_{nested}_{only}_{backward}_{searching}'
          real_labels=(seed+storage+nested+only+backward)%2
          fit_y=y.astype(float)if task and real_labels else y
          data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
          with data.open('w')as f:
            f.write(f'{n} {p} {len(z)} {task} {storage} {nested} {only} {searching} {backward} 2 {real_labels}\n')
            np.savetxt(f,np.asarray(y)[None],fmt='%.17g');np.savetxt(f,np.asarray(truth)[None],fmt='%.17g')
            np.savetxt(f,w[None],fmt='%.17g');np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
          if args.reference_cache:
            assert key in cache and sha(data)==cache[key]['input_sha256'],('cache input mismatch',key)
            expected=cache[key]['raw_reference'];report['cache_hits']+=1
          else:
            model=build(task,nested,only,backward,2);stored=csr_matrix(x)if storage else x;query=csr_matrix(z)if storage else z
            with warnings.catch_warnings():
              warnings.simplefilter('ignore')
              if searching:
                prefix='inner__select__'if nested else'select__'
                grid={prefix+'n_features_to_select':[1,2],prefix+'estimator__'+('alpha'if task==0 else'C'):[.1,1.]if task==0 else[.5,2.]}
                search=GridSearchCV(model,grid,cv=3,scoring='r2'if task==0 else'accuracy').fit(x,fit_y)
                model=search.best_estimator_
              else:model.fit(stored,fit_y,**({}if only else{'tail__sample_weight':w}))
              mask=support(model);prefix=model if only else model[:1];mapped=prefix.transform(query);inverse=prefix.inverse_transform(mapped)
              expected={'mask':mask.astype(int).tolist(),'names':prefix.get_feature_names_out().tolist(),
                'transformed':dense(mapped).tolist(),'inverse':dense(inverse).tolist(),
                'storage':[int(issparse(mapped)),2 if issparse(inverse)else 1]}
              if not only:
                expected['prediction']=model.predict(z).tolist();expected['score']=float(model.score(z,truth))
                if task:
                  expected['probability']=model.predict_proba(z).tolist()
                  expected['decision']=model.decision_function(z).reshape(len(z),-1).tolist()
              if searching:
                expected.update(best_index=int(search.best_index_)+1,mean=search.cv_results_['mean_test_score'].tolist(),
                  std=search.cv_results_['std_test_score'].tolist(),rank=search.cv_results_['rank_test_score'].tolist())
            report['source_calls']+=1
          run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
          record={'case':key,'input_sha256':sha(data),'raw_reference':expected,'returncode':run.returncode}
          if run.returncode:
            (out/(key+'_error.txt')).write_text(run.stdout+run.stderr)
            report['failures'].append({'case':key,'error':'native execution failed'})
          else:
            lines=iter(actual_file.read_text().splitlines());mask=np.fromstring(next(lines),sep=' ',dtype=int);k=int(mask.sum());m=len(z)
            matrix=lambda:np.array([np.fromstring(next(lines),sep=' ')for _ in range(m)])
            actual={'mask':mask,'names':[next(lines)for _ in range(k)],'transformed':matrix(),'inverse':matrix(),
                    'storage':np.fromstring(next(lines),sep=' ',dtype=int)}
            if not only:
              actual['prediction']=np.fromstring(next(lines),sep=' ',dtype=float if task==0 else int)
              if task:actual['probability']=matrix();actual['decision']=matrix()
              actual['score']=float(next(lines))
            if searching:
              actual['best_index']=int(next(lines));actual['mean']=np.fromstring(next(lines),sep=' ')
              actual['std']=np.fromstring(next(lines),sep=' ');actual['rank']=np.fromstring(next(lines),sep=' ',dtype=int)
            assert list(lines)==[],key
            record['actual_sha256']=sha(actual_file)
            for name,wanted in expected.items():
              try:
                if name in['mask','names','storage','best_index','rank']or(name=='prediction'and task):np.testing.assert_array_equal(actual[name],wanted)
                elif name in['transformed','inverse']:np.testing.assert_allclose(actual[name],wanted,atol=0,rtol=0)
                else:np.testing.assert_allclose(actual[name],wanted,atol=2.e-7,rtol=2.e-7)
              except AssertionError as error:report['failures'].append({'case':key,'field':name,'error':str(error)})
          report['cases'].append(record)
          (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
      print(f'seed {seed}: {len(report["cases"])} cases, {len(report["failures"])} differences',flush=True)
    if args.reference_cache:assert len(cache)==len(report['cases'])
    report['status']='passed'if not report['failures']else'failed';(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(report["cases"])} composition cases; {len(report["failures"])} differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
