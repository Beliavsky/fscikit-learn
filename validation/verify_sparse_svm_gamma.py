"""Verify Sparse SVM gamma evidence and plan narrowly scoped executable cleanup."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--directory',type=Path,required=True);ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
 out=a.directory.resolve();root=Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();load=lambda name:json.loads((out/name).read_text())
 early=load('early_cleanup_plan.json');plan=load('cleanup_plan.json') if a.after_cleanup else None
 removed={t['path']:t for t in (plan['files'] if plan else early['files'])};reports={};summary={}
 def check(path,digest):
  p=Path(path).resolve();key=str(p)
  if key in removed:assert not p.exists() and removed[key]['sha256']==digest,key
  else:assert sha(p)==digest,key
 def remember(path):
  p=Path(path).resolve();reports[str(p)]=sha(p);return json.loads(p.read_text())
 package=remember(out/'package.json');assert package['passed'] and package['returncode']==0
 for p,digest in package['inputs_sha256'].items():check(p,digest)
 check(out/'package.log',package['log_sha256']);consumer=Path(package['workspace'])
 check(consumer/'fpm.toml',package['manifest_sha256']);check(consumer/'app/main.f90',package['example_copy_sha256'])
 for p,digest in package['binaries_sha256'].items():check(p,digest)
 snapshot=remember(out/'snapshot.json');assert len(snapshot)==289
 for original,item in snapshot.items():check(original,item['sha256']);check(item['copy'],item['sha256'])
 symbols=remember(out/'package_symbols.json');assert symbols['verified'] and len(symbols['required_symbols'])==1;check(symbols['archive'],symbols['archive_sha256'])
 modules=['sklearn_libsvm_sparse','sklearn_kernel_svm','sklearn_nu_classification','sklearn_svm']
 for profile in ['checked','optimized']:
  data=remember(out/(profile+'.json'));assert data['status']=='complete' and len(data['native'])==17
  assert all(t['returncode']==0 for t in data['native']) and len(data['guards'])==5 and all(t['returncode']!=0 for t in data['guards'])
  assert all(data['inputs_sha256'].get(item['copy'])==item['sha256'] for item in snapshot.values())
  for key in ['inputs_sha256','objects_sha256']:
   for p,digest in data[key].items():check(p,digest)
  for item in data['binaries'].values():check(item['path'],item['sha256'])
  for name in modules:
   obj=next(Path(p) for p in data['objects_sha256'] if Path(p).stem==name)
   check(obj.with_suffix('.mod'),sha(out/'deps_fresh'/(name+'.mod')))
  audits={}
  for name,item in data['audits'].items():
   check(item['path'],item['sha256']);report=remember(item['path'])
   if name=='gamma':
    assert report['configurations']==579 and not report['failures']
    assert all(not r['differences'] and r['ieee_preserved'] for r in report['records'])
    assert {r['estimator'] for r in report['negative_gamma_backend_rejections']}=={'SVC','NuSVC','SVR','NuSVR','OneClassSVM'}
    assert all(r['error'].startswith('ValueError:') for r in report['negative_gamma_backend_rejections'])
    assert report['versions']==dict(sklearn='1.6.1',numpy='2.2.6',scipy='1.15.3')
    hashes=report['inputs_sha256'];audits[name]=dict(configurations=579,backend_rejections=5)
   elif name in ['nu_probability','svc_probability']:
    assert report['configurations']==(524 if name=='nu_probability' else 185) and not report['failures'] and report['rtol']==report['atol']==3e-8
    if name=='nu_probability':assert report['accepted']==449 and report['rejected']==75
    assert report['versions']==dict(sklearn='1.6.1',numpy='2.2.6',scipy='1.15.3')
    hashes=report['inputs_sha256'];audits[name]=dict(configurations=report['configurations'])
   else:
    assert report['strict_parity'] and not report['gaps'];hashes=report['hashes'];audits[name]=dict(fits=len(report['cases']),groups=len(report['checks']))
    if name in ['nusvc','svc']:assert all(native['gamma']==source['gamma'] for native,source in zip(report['actual'],report['expected']))
    if name=='nusvc':
     assert len(report['cases'])==896 and not report['iteration_disagreements']
     baseline=remember(root/'validation/results/nusvc_probability'/(profile+'_csr.json'))
     assert baseline['iteration_disagreements']==[585,587,591]
     assert baseline['cases']==report['cases'] and baseline['expected']==report['expected']

   for p,digest in hashes.items():check(p,digest)
  memory=remember(out/(profile+'_memory.json'));assert memory['passed'] and memory['dense_design_bytes']==4800000000 and memory['peak_working_set_bytes']<memory['limit_bytes']
  check(root/'validation/check_sparse_svm_gamma_memory.py',memory['runner_sha256']);check(data['binaries']['test_sparse_svm_gamma']['path'],memory['executable_sha256'])
  summary[profile]=dict(native_tests=16,examples=1,guards=5,audits=audits,sparse_peak_bytes=memory['peak_working_set_bytes'])
 remember(out/'early_cleanup_plan.json')
 for item in early['files']:
  data=load(item['profile']+'.json');assert item['native_result'] in data['native'] and item['native_result']['returncode']==0
  assert item['sha256']==data['binaries'][item['program']]['sha256'];check(item['path'],item['sha256'])
 changed={'src/sklearn_nu_classification.f90','src/sklearn_svm.f90','src/sklearn_kernel_svm.f90','src/sklearn_libsvm_sparse.f90'}
 unchanged={}
 paths=subprocess.run(['git','ls-files','src'],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,text=True,check=True).stdout.splitlines()
 for name in paths:
  if name in changed:continue
  original=subprocess.run(['git','show','54c2b68:'+name],cwd=root,stdin=subprocess.DEVNULL,capture_output=True,check=True).stdout
  digest=hashlib.sha256(original).hexdigest()
  # Git may use LF while the worktree has CRLF; compare normalized source bytes.
  current=(root/name).read_bytes();assert current.replace(b'\r\n',b'\n')==original.replace(b'\r\n',b'\n'),name
  unchanged[str(root/name)]=sha(root/name)
 license_path=root/'LICENSES/libsvm-COPYRIGHT';assert license_path.is_file()
 if a.after_cleanup:
  verified=load('verification.json');assert verified['verifier_sha256']==sha(__file__)
  for p,digest in verified['reports_sha256'].items():check(p,digest)
  for p,digest in verified['unchanged_sources_sha256'].items():check(p,digest)
  check(license_path,verified['libsvm_license_sha256']);assert all(not Path(p).exists() for p in removed)
  result=dict(all_planned_executables_removed=True,files=len(removed),removed_bytes=sum(t['bytes'] for t in removed.values()),source_object_report_snapshot_hashes_verified=True,free_bytes=shutil.disk_usage(out).free,plan_sha256=sha(out/'cleanup_plan.json'),verification_sha256=sha(out/'verification.json'))
  (out/'cleanup.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));return
 roots=[Path((out/'workspace.txt').read_text().strip()).resolve(),consumer.resolve()];temporary=Path(os.environ['TEMP']).resolve();files=list(early['files'])
 for work in roots:
  assert work.is_relative_to(temporary) and work.name.startswith('fsklearn-sparse-svm-gamma-') and not work.is_symlink()
  for p in work.rglob('*.exe'):
   target=p.resolve();assert target.is_relative_to(work) and not p.is_symlink();files.append(dict(path=str(target),bytes=p.stat().st_size,sha256=sha(p)))
 assert len({t['path'] for t in files})==len(files)
 (out/'cleanup_plan.json').write_text(json.dumps(dict(roots=list(map(str,roots)),files=files),indent=2)+'\n')
 result=dict(artifact_verification_complete=True,implementation='803ff39',overall_sklearn_translation_complete=False,source_strict_parity=False,verifier_sha256=sha(__file__),profiles=summary,reports_sha256=reports,unchanged_sources_sha256=unchanged,libsvm_license_sha256=sha(license_path))
 (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print('Sparse SVM gamma evidence verified; cleanup',len(files),'executables',sum(t['bytes'] for t in files),'bytes')
if __name__=='__main__':main()
