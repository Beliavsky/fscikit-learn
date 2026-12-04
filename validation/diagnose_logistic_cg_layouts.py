"""Explain zero-tolerance CV count gaps without changing strict comparison results."""
from pathlib import Path
import argparse,hashlib,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfMultinomialLoss

def run(report,output):
    audit=json.loads(report.read_text());records=[]
    assert audit['solver']=='newton-cg'
    for item in audit['records']:
        if not item['differences']:continue
        c=item['config'];number=item['case']
        assert c['k']==2 and c['multi']=='multinomial' and c['tol']==0 and c['intercept']
        assert set(item['differences'])<={'class_iterations','native_iterations'}
        assert any('Line Search failed' in message for message in item['source_warnings'])
        n=83;p=4;k=c['k'];rng=np.random.RandomState(1731+k)
        x=rng.normal(size=(n,p));query=rng.normal(size=(13,p));classes=np.arange(k)*13-7
        latent=x@rng.normal(size=(p,k))+rng.normal(size=(n,k))*1.5
        index=latent.argmax(axis=1);index[:6*k]=np.tile(rng.permutation(k),6)
        y=classes[index];weight=rng.uniform(.2,2,n);weight[::17]=0
        balanced=number%3==0;custom=number%3==1
        factors=np.array([n/(k*np.sum(y==label)) if balanced else np.linspace(.4,2,k)[j] if custom else 1. for j,label in enumerate(classes)])
        effective=(weight if c['weighted'] else np.ones(n))*factors[index]
        actual={}
        for line in item['native_output'].splitlines():
            name,*values=line.split();actual[name]=np.array(list(map(float,values)))
        wanted=item['source_expected'];paths=np.asarray(wanted['paths']);native_paths=actual['paths'].reshape(paths.shape,order='F')
        source_iterations=np.asarray(wanted['class_iterations']);native_iterations=actual['class_iterations'].reshape(source_iterations.shape,order='F')
        native_converged=actual['native_converged'].reshape(source_iterations.shape[1:],order='F')
        objective=LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=2),fit_intercept=True)
        diagnostics=[]
        for head,fold,column in np.argwhere(source_iterations!=native_iterations):
            train=actual['train'+str(fold+1)].astype(int)-1;alpha=1/(np.asarray(wanted['grid'])[column]*effective[train].sum())
            entry=dict(fold=int(fold),column=int(column),source_iterations=int(source_iterations[head,fold,column]),
                native_iterations=int(native_iterations[head,fold,column]),native_converged=bool(native_converged[fold,column]))
            for name,array in [('source',paths),('native',native_paths)]:
                row=array[0,fold,column];point=np.stack([-row,row]).ravel(order='F')
                args=(x[train],index[train].astype(float),effective[train],alpha)
                value=objective.loss(point,*args);g=objective.gradient(point,*args)
                entry[name]=dict(loss=float(value),gradient_infinity_norm=float(abs(g).max()))
            assert not entry['native_converged'] and entry['native_iterations']<c['maxiter']
            assert max(entry[name]['gradient_infinity_norm'] for name in ['source','native'])<1e-7
            assert abs(entry['source']['loss']-entry['native']['loss'])<1e-13
            diagnostics.append(entry)
        records.append(dict(case=number,reconstruction='negative/positive published rows including intercept; not the hidden full optimizer points',
                            actual_full_optimizer_point=False,zero_tolerance=True,strict_failures_retained=item['differences'],diagnostics=diagnostics))
    result=dict(report=str(report),report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
        strict_comparison_failures=audit['failures'],records=records,diagnostics_verified=True,strict_iteration_parity=False)
    output.write_text(json.dumps(result,indent=2)+'\n');print('Zero-tolerance Newton-CG CV diagnostics:',len(records),'cases',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    run(a.report,a.output)
