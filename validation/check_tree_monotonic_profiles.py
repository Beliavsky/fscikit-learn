"""Constrained CART/ExtraTree plus retained tree/forest/isolation checked and O3 audits."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import check_isolation_missing_profiles as retained
ROOT=Path(__file__).resolve().parents[1]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    base=a.report.with_name(a.report.stem+'_retained.json')
    retained.TESTS=[*retained.TESTS,'test_tree_monotonic']
    sys.argv=[str(Path(retained.__file__)),'--deps',str(a.deps),'--profile',a.profile,'--report',str(base)]
    retained.main()
    data=json.loads(base.read_text());assert data['verification_complete'] and len(data['native'])==35
    work=base.resolve().parent/base.stem;evidence={}
    for key,script,driver in [('monotonic','compare_tree_monotonic.py','reference_tree_missing_driver'),
                              ('guards','check_tree_monotonic_invalid.py','test_tree_monotonic')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),
                        '--report',str(report)],check=True)
        result=json.loads(report.read_text())
        if key=='monotonic':
            assert result['verification_complete'] and not result['failures']
            assert (result['fixtures'],result['values'])==(4740,736364)
            assert len(result['native_root_identities'])==48 and all(r['passed'] for r in result['native_root_identities'])
            assert len(result['unsafe_reference_probes'])==2
        else:assert result['passed'] and len(result['guards'])==14
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert data['inputs_sha256']=={p:sha(p) for p in data['inputs_sha256']},'audit inputs changed'
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,
        retained=dict(report=str(base),sha256=sha(base)),evidence=evidence),indent=2)+'\n')
    print(a.profile,'Monotonic CART/ExtraTree profile COMPLETE',flush=True)


if __name__=='__main__':main()
