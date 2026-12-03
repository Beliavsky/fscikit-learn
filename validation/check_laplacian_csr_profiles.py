"""Retain sparse products/cosine and verify raw CSR Laplacian kernels."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import check_kernel_csr_product_profiles as retained
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_laplacian_csr.py',ROOT/'validation/compare_cosine_csr.py',
        ROOT/'validation/compare_pairwise_measures.py',ROOT/'validation/check_laplacian_csr_memory.py']
    frozen={str(p):sha(p) for p in paths}
    retained.MODULES=['sklearn_kernel_dispatch','sklearn_pairwise_measures']
    retained.SHIM=a.deps/'windows_locale_copy.o'
    retained.TESTS=[*retained.TESTS,'test_laplacian_csr','test_cosine_csr','test_paired_sparse','test_pairwise_measures']
    retained.DRIVERS=[*retained.DRIVERS,'reference_laplacian_csr_driver','reference_cosine_csr_driver','reference_pairwise_measures_driver']
    base=a.report.with_name(a.report.stem+'_base.json')
    sys.argv=[sys.argv[0],'--deps',str(a.deps),'--profile',a.profile,'--report',str(base)]
    retained.main();work=base.resolve().with_suffix('');evidence={}
    for key,script,driver in [('laplacian','compare_laplacian_csr.py','reference_laplacian_csr_driver'),
                             ('cosine','compare_cosine_csr.py','reference_cosine_csr_driver'),
                             ('pairwise','compare_pairwise_measures.py','reference_pairwise_measures_driver'),
                             ('memory','check_laplacian_csr_memory.py','test_laplacian_csr')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),'--report',str(report)],check=True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,
        retained=dict(report=str(base),sha256=sha(base)),evidence=evidence,inputs_sha256=frozen),indent=2)+'\n')
    print(a.profile,'Raw Laplacian CSR profile COMPLETE',flush=True)
if __name__=='__main__':main()
