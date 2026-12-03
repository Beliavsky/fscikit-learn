"""Verify public RBF/poly/sigmoid parameters, model controls and retained pairwise APIs."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys
import check_kernel_csr_product_profiles as retained
ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--deps',type=Path,required=True)
    ap.add_argument('--profile',choices=['checked','optimized'],required=True);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    paths=[Path(__file__),ROOT/'validation/compare_laplacian_csr.py',ROOT/'validation/compare_cosine_csr.py',
        ROOT/'validation/compare_pairwise_measures.py',ROOT/'validation/check_laplacian_csr_memory.py',ROOT/'validation/compare_manhattan_csr.py',ROOT/'validation/check_manhattan_csr_memory.py',ROOT/'validation/compare_euclidean_csr.py',ROOT/'validation/check_euclidean_csr_memory.py',ROOT/'validation/compare_pairwise_products_csr.py',ROOT/'validation/check_pairwise_products_csr_memory.py',ROOT/'validation/compare_public_kernels.py',ROOT/'validation/check_public_kernels_memory.py',*[ROOT/'validation'/p for p in ['compare_svr_libsvm.py','compare_nusvr_libsvm.py','compare_oneclass_libsvm.py','compare_svc_weighted.py','compare_nusvc_libsvm.py','compare_kernel_svm.py']]]
    frozen={str(p):sha(p) for p in paths}
    retained.MODULES=['sklearn_kernel_dispatch','sklearn_pairwise_products','sklearn_euclidean','sklearn_pairwise_measures','sklearn_public_kernels','sklearn_model_kernels','sklearn_metrics','sklearn']
    retained.SHIM=a.deps/'windows_locale_copy.o'
    retained.TESTS=[*retained.TESTS,'test_public_kernels','test_model_kernel_controls','test_pairwise_products_csr','test_svm','test_svm_regression','test_one_class_svm','test_svr_libsvm','test_nusvr_libsvm','test_oneclass_libsvm','test_svc_weighted','test_nusvc_precomputed','test_euclidean_csr','test_manhattan_csr','test_preprocessing_metrics','test_laplacian_csr','test_cosine_csr','test_paired_sparse','test_pairwise_measures']
    retained.DRIVERS=[*retained.DRIVERS,'reference_public_kernels_driver','reference_pairwise_products_csr_driver','probe_pairwise_products_memory','reference_svr_libsvm_driver','reference_nusvr_libsvm_driver','reference_oneclass_libsvm_driver','reference_svc_weighted_driver','reference_nusvc_libsvm_driver','reference_kernel_svm_driver','reference_euclidean_csr_driver','reference_manhattan_csr_driver','reference_laplacian_csr_driver','reference_cosine_csr_driver','reference_pairwise_measures_driver']
    base=a.report.with_name(a.report.stem+'_base.json')
    sys.argv=[sys.argv[0],'--deps',str(a.deps),'--profile',a.profile,'--report',str(base)]
    retained.main();work=base.resolve().with_suffix('');evidence={}
    for key,script,driver in [('nonlinear_public','compare_public_kernels.py','reference_public_kernels_driver'),
                             ('nonlinear_memory','check_public_kernels_memory.py','test_public_kernels'),
                             ('public_products','compare_pairwise_products_csr.py','reference_pairwise_products_csr_driver'),
                             ('public_memory','check_pairwise_products_csr_memory.py','probe_pairwise_products_memory'),
                             ('svr','compare_svr_libsvm.py','reference_svr_libsvm_driver'),
                             ('nusvr','compare_nusvr_libsvm.py','reference_nusvr_libsvm_driver'),
                             ('oneclass','compare_oneclass_libsvm.py','reference_oneclass_libsvm_driver'),
                             ('svc','compare_svc_weighted.py','reference_svc_weighted_driver'),
                             ('nusvc','compare_nusvc_libsvm.py','reference_nusvc_libsvm_driver'),
                             ('legacy_svm','compare_kernel_svm.py','reference_kernel_svm_driver'),
                             ('euclidean','compare_euclidean_csr.py','reference_euclidean_csr_driver'),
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
    print(a.profile,'Public nonlinear kernels profiles COMPLETE',flush=True)
if __name__=='__main__':main()
