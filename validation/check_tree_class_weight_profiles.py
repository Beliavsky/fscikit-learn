"""Standalone class weights plus retained monotonic/tree/forest/isolation profiles."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import check_isolation_missing_profiles as retained
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    retained.TESTS=[*retained.TESTS,'test_tree_monotonic','test_forest_monotonic','test_tree_class_weight']
    retained.DRIVERS=[*retained.DRIVERS,'reference_forest_monotonic_driver']
    retained.MODULES=['sklearn_tree','sklearn_isolation_forest','sklearn_ensemble']
    base=a.report.with_name(a.report.stem+'_retained.json')
    sys.argv=[str(Path(retained.__file__)),'--deps',str(a.deps),'--profile',a.profile,'--report',str(base)]
    retained.main()
    data=json.loads(base.read_text());assert data['verification_complete'] and len(data['native'])==37
    work=base.resolve().parent/base.stem;evidence={}
    for key,script,driver in [('class_weight','compare_tree_class_weight.py','reference_tree_missing_driver'),
        ('guards','check_tree_class_weight_invalid.py','test_tree_class_weight'),
        ('forest','compare_forest_monotonic.py','reference_forest_monotonic_driver'),
        ('forest_guards','check_forest_monotonic_invalid.py','test_forest_monotonic'),
        ('standalone','compare_tree_monotonic.py','reference_tree_missing_driver'),
        ('standalone_guards','check_tree_monotonic_invalid.py','test_tree_monotonic')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text());assert result.get('verification_complete',True) and result.get('passed',True)
        if key=='class_weight':assert (result['fixtures'],result['values'])==(2214,534540) and not result['failures']
        if key=='guards':assert len(result['guards'])==13 and sum(t['paired'] for t in result['guards'])==8
        if key=='forest':assert (result['stages'],result['groups'])==(2140,184192)
        if key=='standalone':assert (result['fixtures'],result['values'])==(4740,736364) and not result['failures']
        if key.endswith('_guards'):assert len(result['guards'])==14
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert data['inputs_sha256']=={p:sha(p) for p in data['inputs_sha256']}
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,
        retained=dict(report=str(base),sha256=sha(base)),evidence=evidence),indent=2)+'\n')
    print(a.profile,'Standalone tree class-weight profile COMPLETE',flush=True)


if __name__=='__main__':main()
