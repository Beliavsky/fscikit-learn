"""Audit storage-aware FeatureUnion and retained Source/package/profile evidence."""
from pathlib import Path
import argparse,gc,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def canonical(v):return json.dumps(v,sort_keys=True,allow_nan=True)
def oracle_hashes(report):
    return [hashlib.sha256(canonical({k:r[k] for k in ['config','source','source_error','source_error_type'] if k in r}).encode()).hexdigest() for r in report['records']]


def independent(records):
    # Row-list stacking uses no sklearn estimators and no SciPy hstack/sorting.
    from compare_union_mixed import fixture,matrices,equivalent
    counts=dict(configurations=0,sparse_results=0,dense_results=0,empty_results=0,nested=0)
    maximum=0.
    def dense(v):
        _,n,p,_=v['shape'];a=np.zeros((n,p))
        if v['shape'][0]==0:return np.asarray(v['data']).reshape(n,p)
        for i in range(n):
            for k in range(v['indptr'][i]-1,v['indptr'][i+1]-1):a[i,v['indices'][k]-1]+=v['data'][k]
        return a
    def pack(a,layout):
        n,p=a.shape;ptr=[1];col=[];data=[]
        for row in a:
            if layout==0:
                for j,x in enumerate(row,1):
                    if x!=0:col.append(j);data.append(x)
            elif layout==1:
                for j in range(p,0,-1):col.append(j);data.append(row[j-1])
            else:
                for j in range(p,0,-1):
                    if row[j-1]!=0:col.extend([j,j]);data.extend([row[j-1]/2]*2)
            ptr.append(len(col)+1)
        return dict(shape=[1,n,p,len(col)],indptr=ptr,indices=col,data=data)
    def hstack(blocks,n):
        if not blocks:return dict(shape=[0,n,0,-1],indptr=[],indices=[],data=[])
        n=blocks[0]['shape'][1];p=sum(b['shape'][2] for b in blocks)
        assert all(b['shape'][1]==n for b in blocks)
        if all(b['shape'][0]==0 for b in blocks):
            a=np.concatenate([dense(b) for b in blocks],axis=1)
            return dict(shape=[0,n,p,-1],indptr=[],indices=[],data=a.ravel().tolist())
        raw=all(b['shape'][0]==1 for b in blocks)
        packed=[b if b['shape'][0] else pack(dense(b),0) for b in blocks]
        ptr=[1];col=[];data=[]
        for i in range(n):
            row=[];offset=0
            for b in packed:
                for k in range(b['indptr'][i]-1,b['indptr'][i+1]-1):row.append((offset+b['indices'][k],b['data'][k]))
                offset+=b['shape'][2]
            if raw:
                col.extend(j for j,x in row);data.extend(x for j,x in row)
            else:
                accum={}
                for j,x in row:
                    if j in accum:accum[j]+=x
                    else:accum[j]=x
                for j in sorted(accum):col.append(j);data.append(accum[j])
            ptr.append(len(col)+1)
        return dict(shape=[1,n,p,len(col)],indptr=ptr,indices=col,data=data)
    def branch(code,x,layout,calls):
        if code==0:return None
        if code==1:return {k:list(v) for k,v in x.items()}
        if code==2:
            calls[0]+=1;a=dense(x)*2
            return dict(shape=[0,*a.shape,-1],indptr=[],indices=[],data=a.ravel().tolist())
        if code==3:
            calls[1]+=1
            if x['shape'][0]:
                v={k:list(v) for k,v in x.items()};v['data']=(np.asarray(v['data'])*3).tolist();return v
            return pack(dense(x)*3,layout)
        if code==13:return hstack([branch(3,x,layout,calls),branch(1,x,layout,calls)],x['shape'][1])
        raise AssertionError(code)
    def union(c,x,calls):
        blocks=[]
        for i,code in enumerate(c['branches']):
            b=branch(code,x,c['layout'],calls)
            if b is None:continue
            if c['weight']:b['data']=(np.asarray(b['data'])*[0.,-2.,.5][i]).tolist()
            blocks.append(b)
        return hstack(blocks,x['shape'][1])
    for r in records:
        c=r['config']
        if any(b not in [0,1,2,3,13] for b in c['branches']):continue
        assert 'source_error' not in r
        sx,sq=fixture(c);x=matrices(sx) if c['input'] else matrices(sx.toarray())
        q=matrices(sq) if bool(c['input'])^(c['operation']==3) else matrices(sq.toarray())
        calls=[0,0];values=[];width=-1
        if c['operation'] not in [1,3]:
            z=union(c,x,calls);width=z['shape'][2];values.append(z)
        if c['operation']!=2:values.append(union(c,q,calls))
        v=dict(metadata=[4,width,*calls],matrices=values)
        assert equivalent(v,r['native'],rtol=3e-14,atol=1e-15),c
        for a,b in zip(values,r['native']['matrices']):
            maximum=max(maximum,float(np.max(abs(np.asarray(a['data'])-b['data']),initial=0)))
            counts['sparse_results' if a['shape'][0] else 'dense_results']+=1
            counts['empty_results']+=int(a['shape'][2]==0)
        counts['configurations']+=1;counts['nested']+=int(13 in c['branches'])
    assert counts['configurations']==10800
    return dict(counts=counts,max_absolute_data_error=maximum,method='Independent row-list stacking, dense expansion, raw/canonical CSR assembly, callbacks, weights and recursion; shared fixture generation only; no sklearn estimators or SciPy hstack/sorting')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/union_mixed'
    cleanup=read(out/'cleanup.json') if a.after_cleanup else None
    deleted={r['path']:r for r in cleanup['executables']} if cleanup else {};binaries={}
    history=read(out/'external_removal/manifest.json')
    assert history['missing_count']==51
    for path,r in history['retained_files'].items():assert sha(r['copy'])==r['sha256']
    historical=history['recorded_diagnostic_sha256']
    assert set(historical).issubset(history['missing_diagnostic_paths'])
    for path in history['missing_diagnostic_paths']:assert not Path(path).exists()
    if cleanup:assert cleanup['complete']
    def artifact(path,digest):
        if path in deleted:assert not Path(path).exists() and deleted[path]['sha256']==digest,path
        elif path in historical:
            assert not Path(path).exists() and historical[path]==digest,path
        else:assert sha(path)==digest,path
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    assert sha(out/'package.log')==package['log_sha256']
    for path,digest in package['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    snapshot=read(out/'snapshot.json');assert len(snapshot)==290
    for path,r in snapshot.items():assert sha(path)==r['sha256'] and sha(r['copy'])==r['sha256']
    for path,r in read(out/'consumer_artifacts.json').items():assert sha(path)==r['sha256'] and sha(r['copy'])==r['sha256']
    symbols=read(out/'package_symbols.json');assert symbols['verified'] and sha(symbols['archive'])==symbols['archive_sha256']
    first=read(out/'attempt2/diagnostic.json');assert len(first['failures'])==10
    original=oracle_hashes(first);del first;gc.collect()
    corrected=read(out/'diagnostic_corrected.json');expanded=oracle_hashes(corrected)
    assert expanded[:11232]==original and len(expanded)==11376
    audit=read(out/'diagnostic_rejection_audit.json');assert audit['passed'] and audit['accepted']==11344 and len(audit['rejections'])==32
    assert audit['report_sha256']==sha(out/'diagnostic_corrected.json')
    assert read(out/'source_stability.json')['verified']
    del corrected;gc.collect()
    old_mixed=oracle_hashes(read(root/'validation/results/function_mixed/checked_mixed.json'))
    old_csr=read(root/'validation/results/function_csr/diagnostic.json')
    csr_original=[hashlib.sha256(canonical(dict(config=r['config'],source=r['source'])).encode()).hexdigest() for r in old_csr['records']]
    del old_csr;gc.collect()
    assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    from verify_function_mixed import independent as mixed_independent
    from verify_function_csr import independent as csr_independent
    summary={}
    for profile in ['checked','optimized']:
        data=read(out/(profile+'.json'));assert data['status']=='complete'
        for path,digest in data['inputs_sha256'].items():artifact(path,digest)
        for path,digest in data['objects_sha256'].items():artifact(path,digest)
        for path,r in data['retained_objects'].items():
            artifact(path,r['sha256']);assert sha(r['copy'])==r['sha256']
            if path.endswith('.mod'):assert sha(out/'deps_fresh'/Path(path).name)==r['sha256']
        assert len(data['native'])==16 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==9 and all(r['returncode'] and r['expected'] in r['stdout'] for r in data['guards'])
        for r in data['binaries'].values():binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
        suites={};certificates={}
        for key,r in data['audits'].items():
            assert r['returncode']==0 and sha(r['path'])==r['sha256'];report=read(r['path'])
            if key in ['union_mixed','mixed','csr']:
                assert not report['failures']
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                if key=='union_mixed':
                    assert report['configurations']==11376 and oracle_hashes(report)==expanded
                    assert report['rtol']==3e-11 and report['atol']==1e-13
                    errors=[v for v in report['records'] if 'source_error' in v];assert len(errors)==32
                    families={}
                    for v in errors:
                        expected=('RobustScaler source sparse column has more stored entries than rows' if 6 in v['config']['branches'] else 'QuantileTransformer stored column exceeds padded sample size')
                        assert v['returncode'] and v['native_error_observed'] and v['native_error']==expected and expected in v['stdout']
                        families[expected]=families.get(expected,0)+1
                    assert sorted(families.values())==[8,24]
                    certificates[key]=independent(report['records'])
                elif key=='mixed':
                    assert report['configurations']==6480 and oracle_hashes(report)==old_mixed
                    assert report['rtol']==3e-14 and report['atol']==1e-15
                    certificates[key]=mixed_independent(report['records'])
                else:
                    assert report['configurations']==12672
                    assert [hashlib.sha256(canonical(dict(config=v['config'],source=v['source'])).encode()).hexdigest() for v in report['records']]==csr_original
                    assert report['rtol']==2e-14 and report['atol']==1e-15
                    certificates[key]=csr_independent(report['records'])
            else:
                assert all(c['passed'] for c in report['checks']);suites[key]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
            del report;gc.collect()
        memory=read(data['memory']['path']);assert sha(data['memory']['path'])==data['memory']['sha256'] and memory['passed']
        assert memory['executable_sha256']==data['binaries']['test_union_mixed']['sha256']
        summary[profile]=dict(native_programs=16,new_guards=9,certificates=certificates,legacy=suites,peak_working_set_bytes=memory['peak_working_set_bytes'])
    for report_path in [out/'attempt2/diagnostic.json',out/'diagnostic_corrected.json']:
        report=read(report_path)
        for path,digest in report['inputs_sha256'].items():
            if path.endswith('.exe'):artifact(path,digest)
        del report;gc.collect()
    assert read(out/'preliminary_guards.json')['passed']
    unchanged=[]
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        if path in ['src/sklearn.f90','src/sklearn_feature_composition.f90']:continue
        old=subprocess.run(['git','show','28ce0bc:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==285
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_union_mixed.py']}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=a.after_cleanup,profiles=summary,
        snapshot_files=290,historical_binaries_removed_without_current_verification=history['missing_count'],baseline='28ce0bc',unchanged_native_sources=unchanged,executables=binaries,evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('Mixed FeatureUnion verification PASS: stable Source oracles, independent storage composition, package/profile hashes and 285 unchanged native sources',flush=True)


if __name__=='__main__':main()
