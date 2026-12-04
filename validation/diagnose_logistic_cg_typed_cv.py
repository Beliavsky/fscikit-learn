"""Primary Source objectives at full multiclass CV points with strict coordinate gaps."""
from pathlib import Path
import argparse,hashlib,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
from sklearn.linear_model._linear_loss import LinearModelLoss
from sklearn._loss.loss import HalfMultinomialLoss

def run(report,output):
    audit=json.loads(report.read_text());assert audit['solver']=='newton-cg';records=[]
    for item in audit['records']:
        if not item['differences']:continue
        assert item['differences']==['paths']
        c=item['config'];n=49;p=3;k=c['k'];assert k==3
        rng=np.random.RandomState(1337+k);x=rng.normal(size=(n,p));query=rng.normal(size=(9,p))
        weight=rng.uniform(.2,2,n);index=np.arange(n)%k
        wanted=item['source_expected'];paths=np.asarray(wanted['paths']);actual={}
        effective=(weight if c['weighted'] else np.ones(n))*np.asarray(wanted['cw'])[index]
        for line in item['native_output'].splitlines():
            name,*values=line.split();actual[name]=np.array(list(map(float,values)))
        native_paths=actual['paths'].reshape(paths.shape,order='F');diagnostics=[]
        objective=LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=k),fit_intercept=bool(c['intercept']))
        for fold in range(paths.shape[1]):
            train=actual['train'+str(fold+1)].astype(int)-1
            for column in range(paths.shape[2]):
                if np.allclose(paths[:,fold,column],native_paths[:,fold,column],rtol=3e-7,atol=3e-9):continue
                alpha=1/(np.asarray(wanted['grid'])[column]*effective[train].sum())
                entry=dict(fold=fold,column=column,source_tolerance=1e-9)
                args=(x[train],index[train].astype(float),effective[train],alpha)
                for name,array in [('source',paths),('native',native_paths)]:
                    point=array[:,fold,column].ravel(order='F');value=objective.loss(point,*args);g=objective.gradient(point,*args)
                    norm=float(abs(g).max());entry[name]=dict(loss=float(value),gradient_infinity_norm=norm,source_tolerance_met=norm<=1e-9)
                diagnostics.append(entry)
                assert abs(entry['source']['loss']-entry['native']['loss'])<1e-13
                assert all(entry[name]['source_tolerance_met'] for name in ['source','native'])
        assert diagnostics
        records.append(dict(case=item['case'],actual_full_optimizer_point=True,diagnostics=diagnostics,strict_path_coordinate_failure_retained=True))
    result=dict(report=str(report),report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),records=records,
        strict_failures=audit['failures'],diagnostics_verified=True,strict_path_coordinate_parity=False)
    output.write_text(json.dumps(result,indent=2)+'\n');print('Full-point Newton-CG typed CV diagnostics:',len(records),'cases',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--report',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    run(a.report,a.output)
