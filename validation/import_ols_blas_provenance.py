"""Record pinned OpenBLAS small NT GEMM provenance and retain its BSD notice."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parents[1];target=ROOT/'vendor/lapack-svd'
base='https://raw.githubusercontent.com/OpenMathLib/OpenBLAS/v0.3.29/kernel/x86_64/'
names=['dgemm_small_kernel_nt_skylakex.c','dgemm_small_kernel_permit_skylakex.c','KERNEL.SKYLAKEX']
sources=[]
for name in names:
 raw=urllib.request.urlopen(base+name,timeout=60).read()
 sources.append(dict(url=base+name,sha256=hashlib.sha256(raw).hexdigest()))
 if name==names[0]:
  notice=raw.decode().split('*/',1)[0].replace('/***************************************************************************','').strip()+'\n'
  (target/'OPENBLAS-SMALL-GEMM-LICENSE').write_text(notice,encoding='utf-8',newline='\n')
local=ROOT/'src/sklearn_ols_prediction.f90'
record=dict(version='0.3.29',sources=sources,local=local.relative_to(ROOT).as_posix(),
 local_sha256_normalized_lf=hashlib.sha256(local.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
 adaptations=['Small NT alpha=1 beta=0 output-lane FMA order is transcribed in scalar Fortran.',
 'Permit volume M*N*K<=1e6 is retained; single row/target uses existing NumPy GEMV/DDOT adapter; larger products keep the prior MATMUL fallback.',
 'Applies only to unconstrained direct LinearRegression predictions; other regressors and positive OLS are unchanged.'],
 license='OPENBLAS-SMALL-GEMM-LICENSE')
(target/'OLS-BLAS-PROVENANCE.json').write_text(json.dumps(record,indent=2)+'\n')
print('Recorded OLS small GEMM provenance and BSD notice')
