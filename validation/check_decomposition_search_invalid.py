"""Source-matched invalid parameter and branch-path rejections."""
from pathlib import Path
import argparse,json,subprocess,warnings
import numpy as np
from sklearn.pipeline import FeatureUnion
from sklearn.compose import ColumnTransformer
from compare_decomposition_parameters import prototype


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args();checks=[]
    jobs=[(kind,0)for kind in range(12)]+[(1,1),(4,2),(3,3),(4,4),(0,5),(0,6),(0,7),(0,8),(1,9),(4,10),(0,11),(2,12),(3,13),(4,14),(3,15),(0,16),(3,17),(5,18),(11,19)]
    for kind,mode in jobs:
        model=prototype(kind);parameters={'unsupported_parameter':1}
        if mode==1:parameters={'whiten':True}
        if mode==2:parameters={'beta_loss':'not-a-loss'}
        if mode==3:parameters={'iterated_power':'not-auto'}
        if mode==4:parameters={'solver':'cd       invalid suffix'}
        if mode==5:model=FeatureUnion([]);parameters={'missing__n_components':1}
        if mode==6:model=ColumnTransformer([]);parameters={'missing__n_components':1}
        if mode==7:model=FeatureUnion([('reduce','passthrough')]);parameters={'reduce__n_components':1}
        if mode==8:model=ColumnTransformer([],remainder='drop');parameters={'remainder__n_components':1}
        if mode==9:parameters={'whiten':'none'}
        if mode==10:parameters={'init':'auto'}
        if mode==11:parameters={'n_components':0}
        if mode==12:parameters={'n_components':-1}
        if mode==13:parameters={'gamma':-1.}
        if mode==14:parameters={'alpha_H':-1.}
        if mode==15:parameters={'iterated_power':-1}
        if mode==16:parameters={'batch_size':0}
        if mode==17:parameters={'max_iter':0}
        if mode==18:parameters={'max_no_improvement':-1}
        if mode==19:parameters={'transform_alpha':-1.}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');model.set_params(**parameters).fit_transform(np.ones((17,3)))
            rejected=False;error=None
        except (ValueError,AttributeError,TypeError)as exc:rejected=True;error=type(exc).__name__
        p=subprocess.run([str(args.executable),str(kind),str(mode)],text=True,capture_output=True)
        passed=rejected and p.returncode!=0 and 'unexpected accepted'not in p.stdout
        checks.append(dict(kind=kind,mode=mode,passed=passed,source_rejected=rejected,source_error=error,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    args.report.write_text(json.dumps(dict(checks=checks),indent=2)+'\n');assert all(c['passed']for c in checks),checks
    print('Decomposition search guards:',len(checks),'passed')


if __name__=='__main__':main()
