from pathlib import Path
import hashlib,json,shutil,subprocess
root=Path(__file__).resolve().parents[1];out=root/'validation/results/calibration_csr'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
package=json.loads((out/'package.json').read_text());assert package['passed']
work=Path(package['workspace']);archives=list((work/'build').rglob('libcalibration-csr-consumer.a'));assert len(archives)==1,archives
snapshot=out/'deps_fresh';snapshot.mkdir(exist_ok=True);record={}
def copy(p,name):
    target=snapshot/name
    if target.exists():assert sha(target)==sha(p)
    else:shutil.copy2(p,target)
    record[str(p.resolve())]=dict(copy=str(target.resolve()),sha256=sha(p))
copy(archives[0],'dependency.a')
for p in sorted((work/'build').rglob('*.mod')):copy(p,p.name)
copy(root/'validation/results/csc_scaling/deps_fresh/windows_locale_copy.o','windows_locale_copy.o')
assert len(record)>=289,len(record)
(out/'snapshot.json').write_text(json.dumps(record,indent=2)+'\n')
archive=snapshot/'dependency.a'
nm=Path('C:/Programs/Octave-11.1.0/mingw64/bin/nm.exe')
p=subprocess.run([str(nm),str(archive)],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True)
symbols=['__sklearn_calibrated_classifier_MOD_fit_csr','__sklearn_calibrated_classifier_MOD_proba_csr','__sklearn_calibrated_classifier_MOD_score_csr','__sklearn_calibrated_classifier_MOD_sparse_columns','__sklearn_calibrated_classifier_MOD_sigmoid_fit']
assert all(s in p.stdout for s in symbols)
(out/'package_symbols.json').write_text(json.dumps(dict(verified=True,archive=str(archive.resolve()),archive_sha256=sha(archive),required_symbols=symbols),indent=2)+'\n')
print('Snapshot',len(record),'files; CSR calibration symbols verified')
