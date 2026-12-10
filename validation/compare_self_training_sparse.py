"""Raw sklearn 1.6.1 CSR/CSC self-training reference grid."""
import argparse,hashlib,json,os,subprocess,sys,warnings
from pathlib import Path
os.environ.setdefault('LOKY_MAX_CPU_COUNT','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import scipy,sklearn
from scipy.sparse import csr_matrix,csc_matrix
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'validation'))
from compare_self_training import certify_history
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--executable',type=Path,required=True)
    parser.add_argument('--results-dir',type=Path,required=True);args=parser.parse_args()
    out=args.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    report={'sklearn':sklearn.__version__,'scipy':scipy.__version__,'numpy':np.__version__,
            'executable_sha256':sha(args.executable),'oracle_policy':'raw_sklearn','cases':[],'failures':[]}
    for seed in [7,42,2026]:
      rng=np.random.default_rng(seed)
      for classes in [2,3]:
        n,p,m=30,4,7
        target=np.arange(n)%classes;labels=np.array([4,9,17])[:classes]
        centers=rng.uniform(.1,3,(classes,p));x=np.maximum(0,centers[target]+rng.normal(0,.5,(n,p)))
        x[rng.random(x.shape)<.25]=0
        z=np.maximum(0,rng.normal(1,1,(m,p)));truth=labels[np.arange(m)%classes];weights=np.arange(1,m+1,dtype=float)
        for base in range(3):
          for mode in range(6):
            cap=[10,1,0,-1,2,10][mode];criterion='k_best' if mode in [3,4] else 'threshold'
            threshold=[.75,.999999,.75,.75,.75,.5][mode];k_best=2
            y=labels[target].copy()
            if mode!=5:y[classes*3:]=-1
            estimator=[MultinomialNB(),KNeighborsClassifier(n_neighbors=3,algorithm='brute',weights='distance'),
                       LogisticRegression(C=.8,solver='lbfgs',tol=1.e-10,max_iter=500)][base]
            for fit_storage in [1,2]:
              stored=[None,csr_matrix,csc_matrix][fit_storage](x)
              with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                reference=SelfTrainingClassifier(estimator,threshold=threshold,criterion=criterion,k_best=k_best,
                    max_iter=None if cap==-1 else cap).fit(stored,y)
              for query_storage in [0,1,2]:
                case=f'{seed}_{classes}_{base}_{mode}_{fit_storage}_{query_storage}'
                data=out/(case+'.txt');actual_file=out/(case+'_actual.txt')
                with data.open('w')as f:
                  f.write(f'{n} {p} {m} {base} {int(criterion=="k_best")} {cap} {k_best} 3 1 {threshold} {fit_storage} {query_storage}\n')
                  np.savetxt(f,y[None],fmt='%d');np.savetxt(f,truth[None],fmt='%d');np.savetxt(f,weights[None])
                  np.savetxt(f,x,fmt='%.17g');np.savetxt(f,z,fmt='%.17g')
                run=subprocess.run([str(args.executable.resolve()),str(data),str(actual_file)],capture_output=True,text=True)
                if run.returncode:raise RuntimeError(case+': '+run.stdout+run.stderr)
                lines=iter(actual_file.read_text().splitlines());iterations=int(next(lines));reason=next(lines).strip()
                integers=lambda:np.fromstring(next(lines),sep=' ',dtype=int)
                matrix=lambda:np.array([np.fromstring(next(lines),sep=' ')for _ in range(m)])
                actual=dict(classes=integers(),transduction=integers(),history=integers(),prediction=integers(),probability=matrix())
                if base!=1:actual['log_probability']=matrix()
                if base==2:actual['decision']=matrix()
                actual['score']=float(next(lines));assert list(lines)==[]
                query=z if query_storage==0 else [None,csr_matrix,csc_matrix][query_storage](z)
                def expected(model):
                  # sklearn 1.6 forwards score weights through metadata routing.
                  # The native API exposes the same weight array directly.
                  with sklearn.config_context(enable_metadata_routing=True):
                    if isinstance(model,SelfTrainingClassifier):
                      model.estimator.set_score_request(sample_weight=True)
                      model.estimator_.set_score_request(sample_weight=True)
                    score=model.score(query,truth,sample_weight=weights)
                  values=dict(classes=model.classes_,prediction=model.predict(query),probability=model.predict_proba(query),score=score)
                  if base!=1:values['log_probability']=model.predict_log_proba(query)
                  if base==2:values['decision']=model.decision_function(query).reshape(m,-1)
                  return values
                wanted=expected(reference)
                wanted.update(transduction=reference.transduction_,history=reference.labeled_iter_)
                record={'case':case,'input_sha256':sha(data),'actual_sha256':sha(actual_file),
                        'iterations':iterations,'termination':reason,'raw_reference':{k:np.asarray(v).tolist()for k,v in wanted.items()},
                        'raw_reference_iterations':reference.n_iter_,'raw_reference_termination':reference.termination_condition_}
                history_equal=np.array_equal(actual['history'],reference.labeled_iter_)and np.array_equal(actual['transduction'],reference.transduction_)
                if not history_equal:
                  with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    certified,ties=certify_history(estimator,stored,y,actual,iterations,reason,threshold,criterion,k_best,cap)
                  assert criterion=='k_best' and ties>0,case
                  record['tied_cutoff_certificate']=ties
                  wanted=expected(certified);wanted.update(transduction=actual['transduction'],history=actual['history'])
                else:
                  assert(iterations,reason)==(reference.n_iter_,reference.termination_condition_),case
                for name,value in wanted.items():
                  try:
                    if name in ['classes','prediction','transduction','history']:np.testing.assert_array_equal(actual[name],value)
                    else:np.testing.assert_allclose(actual[name],value,rtol=2.e-7,atol=2.e-7)
                  except AssertionError as error:
                    report['failures'].append({'case':case,'field':name,'error':str(error)})
                report['cases'].append(record)
      print(f'seed {seed}: {len(report["cases"])} cases, {len(report["failures"])} differences',flush=True)
    report['status']='passed' if not report['failures'] else 'failed'
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(report["cases"])} cases; {len(report["failures"])} differences',flush=True)
    if report['failures']:raise SystemExit(1)
if __name__=='__main__':main()
