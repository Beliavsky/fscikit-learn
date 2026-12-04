"""Record fixed-probability quantile error; do not claim bitwise SciPy parity."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
import scipy
from scipy.stats import chi2


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True)
    ap.add_argument('--report',type=Path,required=True);a=ap.parse_args()
    degrees=list(range(1,2049))+[4096,10000,100000,1000000,2147483647]
    inp=a.report.with_suffix('.in');out=a.report.with_suffix('.out')
    inp.write_text(str(len(degrees))+'\n'+'\n'.join(map(str,degrees))+'\n')
    subprocess.run([str(a.executable),str(inp),str(out)],stdin=subprocess.DEVNULL,check=True)
    actual=np.loadtxt(out);expected=np.array([[chi2.isf(q,p) for q in [.5,.025]] for p in degrees])
    ulps=(actual-expected)/np.spacing(expected)
    differences=[dict(degrees=degrees[i],probability=[.5,.025][j],actual=float(actual[i,j]),
                      expected=float(expected[i,j]),ulp=float(ulps[i,j])) for i,j in np.argwhere(actual!=expected)]
    passed=actual.shape==expected.shape and np.isfinite(actual).all() and np.max(np.abs(ulps))<=8
    headers=Path(scipy.__file__).parent/'special/xsf/cephes'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    a.report.write_text(json.dumps(dict(passed=bool(passed),configurations=int(actual.size),
        bitwise_equal=int((actual==expected).sum()),max_ulp_error=float(np.max(np.abs(ulps))),differences=differences,
        limitation='Strict support decisions can differ within these few-ULP quantile errors.',
        scipy=scipy.__version__,executable_sha256=sha(a.executable),source_sha256={str(p):sha(p) for p in
          [headers/n for n in ['igami.h','igam.h','lanczos.h','gamma.h','ndtr.h','unity.h','igam_asymp_coeff.h']]}),indent=2)+'\n')
    print('Robust quantiles:',actual.size,'values;',len(differences),'non-bitwise values; max ULP',np.max(np.abs(ulps)),flush=True)
    raise SystemExit(not passed)


if __name__=='__main__':main()
