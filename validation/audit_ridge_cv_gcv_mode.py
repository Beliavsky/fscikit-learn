"""Audit intentional wide-design routing changes against previous native output."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--new-report',type=Path,required=True)
    p.add_argument('--previous-report',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    read=lambda path:json.loads(Path(path).read_text())
    sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    new,old=read(args.new_report),read(args.previous_report)
    for key in ['input_sha256','source_cases_sha256','failures','cases','groups','matching_rejections']:
        assert new[key]==old[key],key
    paths=[Path(report['data_directory']) for report in [old,new]]
    for folder,report in zip(paths,[old,new]):
        for name,key in [('input.txt','input_sha256'),('output.txt','output_sha256'),('source_cases.json','source_cases_sha256')]:
            assert sha(folder/name)==report[key],(name,key)
    records=read(paths[1]/'source_cases.json')
    tokens=[iter((folder/'output.txt').read_text().split()) for folder in paths]
    changes=[];groups=0
    for case,record in enumerate(records):
        n=len(record['y']);features=len(record['x'][0]);count=len(record['alphas'])
        for field,length,exact in [('alpha',1,True),('best_score',1,False),('intercept',1,False),
                ('metadata',2,True),('candidate_scores',count,False),('coefficients',features,False),
                ('predictions',n,False),('matrix_predictions',n,False)]:
            before,after=[np.array([float(next(stream)) for _ in range(length)]) for stream in tokens]
            groups+=1
            same=np.array_equal(before,after,equal_nan=True)
            if same:continue
            assert not exact,(case,field,'discrete state changed')
            assert record['cv']==0 and n<=features,(case,field,'non-wide route changed')
            assert np.allclose(before,after,rtol=3.e-8,atol=3.e-8,equal_nan=True),(case,field,before,after)
            changes.append(dict(case=case,field=field,n=n,p=features,old=before.tolist(),new=after.tolist()))
    assert groups==new['groups'] and all(next(stream,None) is None for stream in tokens)
    result=dict(status='pass',groups=groups,changed_groups=len(changes),changes=changes,
        exact_discrete_state=True,only_wide_loo_changed=True,source_failure_arrays_identical=True,
        report_hashes={str(path.resolve()):sha(path) for path in [args.new_report,args.previous_report]},
        artifacts={str((folder/name).resolve()):sha(folder/name) for folder in paths
                   for name in ['input.txt','output.txt','source_cases.json']})
    args.report.write_text(json.dumps(result,indent=2)+'\n')
    print(groups,'old/new groups;',len(changes),'wide-LOO rounding changes; discrete state and source failures unchanged')


if __name__=='__main__':main()
