"""Verify the independent PCA module is an exact relocation of its implementation."""
from pathlib import Path
import hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1]

def audit():
    prior=subprocess.run(['git','show','724df27d:src/sklearn_decomposition.f90'],cwd=ROOT,
                         capture_output=True,check=True).stdout.decode('ascii').replace('\r\n','\n')
    old=prior;parts={}
    for name,start,end in [('interface','  abstract interface\n','  type :: pca\n'),
                           ('type','  type :: pca\n','  type :: truncated_svd\n'),
                           ('csc','  subroutine pca_fit_csc(','  subroutine svd_fit_csc('),
                           ('names','  function pca_names(','  function svd_names('),
                           ('numeric','  subroutine oriented_eigen(','  subroutine svd_controls(')]:
        a=old.index(start);b=old.index(end,a);parts[name]=old[a:b];old=old[:a]+old[b:]
    old=old.replace('module sklearn_decomposition\n','module sklearn_decomposition\n  use sklearn_pca,only:pca,arpack_svd_factors,pca_complete_columns\n',1)
    assert old==(ROOT/'src/sklearn_decomposition.f90').read_text()
    module=(ROOT/'src/sklearn_pca.f90').read_text()
    for name,part in parts.items():assert module.count(part)==1,name
    a=prior.index('  function decomposition_csc_rows(');b=prior.index('  ! CSC inputs retain ownership',a)
    assert module.count(prior[a:b])==1
    return dict(baseline='724df27d',preserved_parts={k:hashlib.sha256(v.encode()).hexdigest() for k,v in parts.items()})

if __name__=='__main__':print(audit())
