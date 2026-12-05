"""Separation and returned/cached-objective diagnostics for strict coefficient gaps."""
from pathlib import Path
import argparse,hashlib,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfMultinomialLoss

def run(report,output):
    data=json.loads(report.read_text());records=[]
    for item in data['records']:
        if not item['differences']:continue
        c=item['config'];assert item['differences']==['point'] and c['alpha']==0 and c['c']>1
        assert item['source_converged'] and not item['source_fallback']
        n,p,k=c['n'],c['p'],c['c'];rng=np.random.RandomState(7781+n+p+k)
        x=rng.normal(size=(n,p));x[abs(x)<.6]=0;target=rng.randint(0,k,n)
        weight=rng.uniform(.1,2,n);initial=np.asfortranarray(rng.normal(size=(k,p+c['intercept']))*.12)
        native=np.fromstring(item['stdout'].splitlines()[5],sep=' ')
        matrix=csr_matrix(x) if c['storage'] else x
        objective=LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=k),fit_intercept=bool(c['intercept']))
        result=dict(case=item['case'],strict_coefficient_failure_retained=True,cached_raw_is_reconstructed=True)
        all_prob=[]
        for name,flat in [('source',np.array(item['source_point'])),('native',native)]:
            point=flat.reshape(initial.shape,order='F');raw=x@point[:,:p].T
            if c['intercept']:raw+=point[:,p]
            true_raw=raw[np.arange(n),target];other=raw.copy();other[np.arange(n),target]=-np.inf
            margin=true_raw-other.max(axis=1)
            probabilities=np.exp(raw-raw.max(axis=1)[:,None]);probabilities/=probabilities.sum(axis=1)[:,None];all_prob.append(probabilities)
            value=objective.loss(flat,matrix,target.astype(float),weight,0.);gradient=objective.gradient(flat,matrix,target.astype(float),weight,0.)
            # Source inner_solve zeroes the last class coefficients without
            # recomputing the cached initial predictions. Reconstruct that
            # invariant, up to a common softmax shift removed by finalize.
            cached=raw.copy();cached[:,-1]+=x@initial[-1,:p]
            if c['intercept']:cached[:,-1]+=initial[-1,p]
            cached_value=objective.loss(flat,matrix,target.astype(float),weight,0.,raw_prediction=cached)
            cached_gradient=objective.gradient(flat,matrix,target.astype(float),weight,0.,raw_prediction=cached)
            result[name]=dict(minimum_class_margin=float(margin.min()),loss=float(value),gradient_infinity_norm=float(abs(gradient).max()),
                reconstructed_cached_loss=float(cached_value),reconstructed_cached_gradient_infinity_norm=float(abs(cached_gradient).max()))
            assert margin.min()>0,'strictly separating ray required for unpenalized diagnostic'
            assert abs(cached_gradient).max()<=1e-9
        result['maximum_probability_difference']=float(abs(all_prob[0]-all_prob[1]).max())
        assert result['maximum_probability_difference']<1e-8
        records.append(result)
    output.write_text(json.dumps(dict(report=str(report),report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),records=records,
        diagnostics_verified=True,strict_coefficient_parity=False),indent=2)+'\n')
    print('Unregularized Cholesky separation diagnostics:',len(records),'cases',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    run(a.report,a.output)
