"""Verify public Euclidean distances, supplied norms and retained pairwise kernels."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import check_kernel_csr_product_profiles as retained
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_laplacian_csr.py',ROOT/'validation/compare_cosine_csr.py',
        ROOT/'validation/compare_pairwise_measures.py',ROOT/'validation/check_laplacian_csr_memory.py',ROOT/'validation/compare_manhattan_csr.py',ROOT/'validation/check_manhattan_csr_memory.py',ROOT/'validation/compare_euclidean_csr.py',ROOT/'validation/check_euclidean_csr_memory.py']
    frozen={str(p):sha(p) for p in paths}
    retained.MODULES=['sklearn_kernel_dispatch','sklearn_euclidean','sklearn_pairwise_measures','sklearn_metrics','sklearn']
    retained.SHIM=a.deps/'windows_locale_copy.o'
    retained.TESTS=[*retained.TESTS,'test_euclidean_csr','test_manhattan_csr','test_preprocessing_metrics','test_laplacian_csr','test_cosine_csr','test_paired_sparse','test_pairwise_measures']
    retained.DRIVERS=[*retained.DRIVERS,'reference_euclidean_csr_driver','reference_manhattan_csr_driver','reference_laplacian_csr_driver','reference_cosine_csr_driver','reference_pairwise_measures_driver']
    base=a.report.with_name(a.report.stem+'_base.json')
    sys.argv=[sys.argv[0],'--deps',str(a.deps),'--profile',a.profile,'--report',str(base)]
    retained.main();work=base.resolve().with_suffix('');evidence={}
    for key,script,driver in [('euclidean','compare_euclidean_csr.py','reference_euclidean_csr_driver'),
                             ('euclidean_memory','check_euclidean_csr_memory.py','test_euclidean_csr'),
                             ('manhattan','compare_manhattan_csr.py','reference_manhattan_csr_driver'),
                             ('manhattan_memory','check_manhattan_csr_memory.py','test_manhattan_csr'),
                             ('laplacian','compare_laplacian_csr.py','reference_laplacian_csr_driver'),
                             ('cosine','compare_cosine_csr.py','reference_cosine_csr_driver'),
                             ('pairwise','compare_pairwise_measures.py','reference_pairwise_measures_driver'),
                             ('memory','check_laplacian_csr_memory.py','test_laplacian_csr')]:
        report=a.report.with_name(a.report.stem+'_'+key+'.json')
        subprocess.run([sys.executable,str(ROOT/'validation'/script),'--executable',str(work/(driver+'.exe')),'--report',str(report)],check=True)
        evidence[key]=dict(report=str(report),sha256=sha(report))
    assert frozen=={str(p):sha(p) for p in paths}
    a.report.write_text(json.dumps(dict(verification_complete=True,profile=a.profile,
        retained=dict(report=str(base),sha256=sha(base)),evidence=evidence,inputs_sha256=frozen),indent=2)+'\n')
    print(a.profile,'Public Euclidean profile COMPLETE',flush=True)
if __name__=='__main__':main()
