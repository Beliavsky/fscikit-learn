"""Raw sklearn 1.6.1 sequential-selection storage/base/scoring reference grid."""
import argparse,hashlib,json,os,subprocess,warnings
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import sklearn,scipy
from scipy.sparse import csr_matrix,csc_matrix,issparse
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression,Ridge,LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier,KNeighborsRegressor
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score,mean_absolute_error
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def custom_classifier(model,x,y):return accuracy_score(y,model.predict(x))
def custom_regressor(model,x,y):return -mean_absolute_error(y,model.predict(x))
def estimator(base):
    return {0:LinearRegression,1:lambda:Ridge(alpha=.7,solver='svd'),2:lambda:KNeighborsRegressor(3,algorithm='brute'),
      3:lambda:LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500),4:GaussianNB,
      5:lambda:KNeighborsClassifier(3,algorithm='brute'),6:DummyRegressor,
      7:lambda:DecisionTreeClassifier(max_depth=3,random_state=7),8:lambda:DecisionTreeRegressor(max_depth=3,random_state=7)}[base]()
def dense(x):return x.toarray()if issparse(x)else np.asarray(x)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--reference-cache',type=Path)
    args=parser.parse_args()
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    report={'sklearn':sklearn.__version__,'scipy':scipy.__version__,'numpy':np.__version__,
      'oracle_policy':'raw_sklearn','executable_sha256':sha(args.executable),'cases':[],'failures':[],'matching_rejections':[],
      'source_calls':0,'reference_cache_hits':0}
    cached={}
    if args.reference_cache:
      cache=json.loads(args.reference_cache.read_text())
      assert cache['status']=='passed'and cache['oracle_policy']=='raw_sklearn'
      assert(cache['sklearn'],cache['scipy'],cache['numpy'])==(sklearn.__version__,scipy.__version__,np.__version__)
      cached={c['case']:c for c in cache['cases']};assert len(cached)==len(cache['cases'])
      report['reference_cache_sha256']=sha(args.reference_cache)
    cases=[]
    for seed,n,p in [(7,36,5),(42,41,6)]:
      rng=np.random.default_rng(seed);x=rng.normal(size=(n,p))*np.linspace(.7,1.4,p)
      for j in range(p):x[j,j]=0
      query=rng.normal(size=(7,p));response=2.3*x[:,1]-1.7*x[:,3]+rng.normal(size=n)*.35
      for base,classes in [(0,0),(1,0),(2,0),(6,0),(8,0),(3,2),(3,3),(4,2),(4,3),(5,2),(5,3),(7,2),(7,3)]:
        y=response if not classes else np.minimum(classes-1,np.argsort(np.argsort(response))*classes//n)
        for storage in [0,1,2]:
          for backward in [0,1]:
            for mode in range(6):
              count=1 if mode==1 else 2;fractional=int(mode in [3,4]);fraction=1. if mode==4 else .5
              use_tol=int(mode==2);tol=(-.03 if backward else .03)if use_tol else 0.
              if mode==2:count=0
              named=('neg_mean_absolute_error'if not classes else'neg_log_loss')if mode==1 else \
                ('neg_mean_squared_error'if not classes else'balanced_accuracy')if mode==3 else'auto'
              cases.append((f'{seed}_{base}_{classes}_{storage}_{backward}_{mode}',x,query,y,base,storage,backward,4,count,fractional,fraction,use_tol,tol,int(mode in[4,5]),int(mode==5),named))
    # Undefined one-row R2 scores retain Python max's first-candidate behavior.
    x=np.column_stack([np.arange(8.),np.arange(8.)**2,np.arange(8.)%3]);y=np.arange(8.)
    for storage in [0,1,2]:
      for backward in [0,1]:
        cases.append((f'nan_{storage}_{backward}',x,x[:3],y,6,storage,backward,8,2,0,.5,0,0.,0,0,'auto'))
        # Forward fractional selection can yield an empty support mask.
        cases.append((f'zero_{storage}_{backward}',x,x[:3],y,6,storage,backward,4,0,1,.01,0,0.,0,0,'auto'))
      for base in [4,6]:
        cases.append((f'no_fit_cv_{storage}_{base}',x,x[:3],y.astype(int)%2 if base==4 else y,base,storage,1,100,0,1,1.,0,0.,0,0,'auto'))
    for index,case in enumerate(cases):
      key,x,query,y,base,storage,backward,cv,count,fractional,fraction,use_tol,tol,fold_mode,callback,named=case
      n,p=x.shape;m=len(query);classifier=base in[3,4,5,7]
      stored=x if storage==0 else [None,csr_matrix,csc_matrix][storage](x)
      stored_query=query if storage==0 else [None,csr_matrix,csc_matrix][storage](query)
      split=list(KFold(3).split(x))if fold_mode else cv
      scoring=None if named=='auto'else named
      if callback:scoring=custom_classifier if classifier else custom_regressor
      expected_error=None;expected=None
      if args.reference_cache:
        assert key in cached,key
        expected=cached[key]['raw_reference'];expected_error=cached[key]['raw_reference_error']
        report['reference_cache_hits']+=1
      else:
        report['source_calls']+=1
        with warnings.catch_warnings():
          warnings.simplefilter('ignore')
          try:
            model=SequentialFeatureSelector(estimator(base),n_features_to_select=fraction if fractional else'auto'if count==0 else count,
              direction='backward'if backward else'forward',tol=tol if use_tol else None,scoring=scoring,cv=split).fit(stored,y)
            z=model.transform(stored_query)
            expected={'shape':[int(model.n_features_in_),int(model.n_features_to_select_)],'mask':model.get_support().astype(int).tolist(),
                      'indices':(model.get_support(indices=True)+1).tolist(),'names':model.get_feature_names_out().tolist(),'transformed':dense(z).tolist()}
            if model.n_features_to_select_:expected['inverse']=dense(model.inverse_transform(z)).tolist()
          except Exception as e:expected_error={'type':type(e).__name__,'message':str(e)}
      data=out/(key+'.txt');actual_file=out/(key+'_actual.txt')
      with data.open('w')as f:
        f.write(f'{n} {p} {m} {base} {storage} {backward} {cv} {count} {fractional} {fraction} {use_tol} {tol} {fold_mode} {callback}\n{named}\n')
        np.savetxt(f,np.asarray(y)[None],fmt='%.17g');np.savetxt(f,x,fmt='%.17g');np.savetxt(f,query,fmt='%.17g')
      if args.reference_cache:assert sha(data)==cached[key]['input_sha256'],('reference cache input differs',key)
      run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
      record={'case':key,'input_sha256':sha(data),'raw_reference':expected,'raw_reference_error':expected_error,'native_returncode':run.returncode}
      if expected_error:
        if run.returncode and'fscikit-learn:'in run.stdout+run.stderr:
          report['matching_rejections'].append(record)
        else:report['failures'].append({'case':key,'error':'Source rejected but native did not reject normally'})
      elif run.returncode:
        log=out/(key+'_error.txt');log.write_text(run.stdout+run.stderr)
        report['failures'].append({'case':key,'error':'native rejected Source acceptance','log':str(log)})
      else:
        lines=iter(actual_file.read_text().splitlines());shape=np.fromstring(next(lines),sep=' ',dtype=int);selected=shape[1]
        actual={'shape':shape,'mask':np.fromstring(next(lines),sep=' ',dtype=int),'indices':np.fromstring(next(lines),sep=' ',dtype=int),
                'names':[next(lines)for _ in range(selected)],'transformed':np.array([np.fromstring(next(lines),sep=' ')for _ in range(m)])}
        if selected:actual['inverse']=np.array([np.fromstring(next(lines),sep=' ')for _ in range(m)])
        assert list(lines)==[],key
        record['actual_sha256']=sha(actual_file)
        for name,value in expected.items():
          try:
            if name in['transformed','inverse']:np.testing.assert_allclose(actual[name],value,rtol=0,atol=0)
            else:np.testing.assert_array_equal(actual[name],value)
          except AssertionError as e:report['failures'].append({'case':key,'field':name,'error':str(e)})
      report['cases'].append(record)
      if index%100==99:
        (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(f'{index+1}/{len(cases)} cases; {len(report["failures"])} differences',flush=True)
    report['status']='passed'if not report['failures']else'failed'
    if args.reference_cache:assert len(cached)==len(cases)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(cases)} cases, {len(report["matching_rejections"])} matching rejections, {len(report["failures"])} differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
