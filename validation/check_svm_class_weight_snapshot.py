"""Immediately preserve real-package consumer artifacts before temporary cache cleanup."""
from pathlib import Path
import hashlib,json,shutil,subprocess


def capture(root,out,work):
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    package=json.loads((out/'package.json').read_text());assert package['passed']
    snapshot=out/'deps_fresh';snapshot.mkdir(exist_ok=True);record={}
    archives=list((work/'build').rglob('libsvm-class-weight-consumer.a'));assert len(archives)==1,archives
    def copy(p,name):
        target=snapshot/name
        if target.exists():assert sha(target)==sha(p)
        else:shutil.copy2(p,target)
        record[str(p.resolve())]=dict(copy=str(target.resolve()),sha256=sha(p))
    copy(archives[0],'dependency.a')
    for p in sorted((work/'build').rglob('*.mod')):copy(p,p.name)
    copy(root/'validation/results/csc_scaling/deps_fresh/windows_locale_copy.o','windows_locale_copy.o')
    assert len(record)==289,len(record)
    (out/'snapshot.json').write_text(json.dumps(record,indent=2)+'\n')
    durable={}
    for p,name in [(work/'fpm.toml','consumer_manifest.toml'),(work/'app/main.f90','consumer_main.f90'),(work/'build/compile_commands.json','consumer_compile_commands.json')]:
        target=out/name;shutil.copy2(p,target);durable[str(p.resolve())]=dict(copy=str(target.resolve()),sha256=sha(p))
    assert durable[str((work/'fpm.toml').resolve())]['sha256']==package['manifest_sha256']
    assert durable[str((work/'app/main.f90').resolve())]['sha256']==package['example_copy_sha256']
    (out/'consumer_artifacts.json').write_text(json.dumps(durable,indent=2)+'\n')
    nm=Path('C:/Programs/Octave-11.1.0/mingw64/bin/nm.exe');archive=snapshot/'dependency.a'
    p=subprocess.run([str(nm),str(archive)],stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True)
    symbols=['__sklearn_svm_MOD_set_weight_map','__sklearn_svm_MOD_set_weight_mode','__sklearn_svm_MOD_reset_svc_fit','__sklearn_nu_classification_MOD_set_weight_map','__sklearn_search_adapters_MOD_set_search_params']
    assert all(s in p.stdout for s in symbols)
    (out/'package_symbols.json').write_text(json.dumps(dict(verified=True,archive=str(archive.resolve()),archive_sha256=sha(archive),required_symbols=symbols),indent=2)+'\n')
    print('Preserved',len(record),'package snapshot files, consumer metadata and five weight-configuration/clone/search symbols',flush=True)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/svm_class_weight'
    capture(root,out,Path(json.loads((out/'package.json').read_text())['workspace']))
