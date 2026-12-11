"""Replay retained raw calibration references without hiding exact-label gaps."""
from pathlib import Path
import argparse,hashlib,json,subprocess
import numpy as np
import sklearn,scipy
from compare_calibration_csr import encode
ROOT=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--executable',type=Path,required=True);ap.add_argument('--results-dir',type=Path,required=True)
    a=ap.parse_args();out=a.results_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    cache=ROOT/'validation/results/calibration_csr/checked_csr.json';prior=json.loads(cache.read_text())
    assert prior['versions']==dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__)
    generator=ROOT/'validation/compare_calibration_csr.py';assert sha(generator)==prior['inputs_sha256'][str(generator)]
    records=prior['records'];accepted=[r for r in records if r['source_error'] is None];rejected=[r for r in records if r['source_error'] is not None]
    data=out/'batch.txt';actual=out/'batch_actual.txt';data.write_text(str(len(accepted))+'\n'+''.join(encode(r['config']) for r in accepted))
    run=subprocess.run([str(a.executable),str(data),str(actual)],capture_output=True,text=True)
    (out/'batch.log').write_text(run.stdout+run.stderr);assert run.returncode==0,(run.stdout,run.stderr)
    lines=actual.read_text().splitlines();assert len(lines)==5*len(accepted)
    result=dict(status='running',cache_sha256=sha(cache),generator_sha256=sha(generator),executable_sha256=sha(a.executable),cases=[],failures=[],new_differences=[],retained_label_gaps=prior['failures'])
    for i,record in enumerate(accepted):
        block=lines[5*i:5*i+5];ident,unchanged,k,pairs,maps=map(int,block[0].split());assert ident==i+1
        native=dict(classes=np.fromstring(block[1],sep=' ').tolist(),prediction=np.fromstring(block[2],sep=' ').tolist(),proba=np.fromstring(block[3],sep=' ').reshape((7,k),order='F').tolist(),score=float(block[4]),pairs=pairs,maps=maps,prototype_unchanged=unchanged==1)
        diffs=[]
        for key,wanted in record['source'].items():
            good=np.allclose(native[key],wanted,rtol=3.e-6,atol=3.e-6,equal_nan=True) if key=='proba' else np.array_equal(native[key],wanted)
            if not good:diffs.append(key)
        item=dict(case=record['case'],differences=diffs,native=native);result['cases'].append(item)
        if diffs:result['failures'].append(record['case'])
        if any(field not in record['differences'] for field in diffs):result['new_differences'].append(item)
        if diffs and record['differences']:
            if not np.allclose(native['proba'],record['native']['proba'],rtol=0,atol=8*np.finfo(float).eps,equal_nan=True):
                result['new_differences'].append(dict(case=record['case'],field='retained probability drift'))
    for record in rejected:
        data=out/(str(record['case'])+'.txt');data.write_text('1\n'+encode(record['config']))
        run=subprocess.run([str(a.executable),str(data),str(out/'rejected_actual.txt')],capture_output=True,text=True)
        text=run.stdout+run.stderr;(out/(str(record['case'])+'.log')).write_text(text)
        if not(run.returncode and 'fscikit-learn:' in text and not any(v in text for v in ['SIGFPE','SIGSEGV','Fortran runtime error'])):result['new_differences'].append(dict(case=record['case'],field='rejection'))
        result['cases'].append(dict(case=record['case'],matching_rejection=bool(run.returncode)))
    result['resolved_historical_label_gaps']=[case for case in prior['failures'] if case not in result['failures']]
    result['status']='failed' if result['new_differences'] else 'passed_with_retained_label_gaps' if result['failures'] else 'passed'
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'{len(records)} retained cases; {len(result["failures"])} retained exact-label gaps; {len(result["new_differences"])} new differences',flush=True)
    if result['status']=='failed':raise SystemExit(1)

if __name__=='__main__':main()
