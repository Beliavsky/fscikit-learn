"""Audit ColumnTransformer storage decisions and frozen reference/package evidence."""
from pathlib import Path
import argparse,gc,hashlib,json,os,subprocess
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def canonical(v):return json.dumps(v,sort_keys=True,allow_nan=True)
def oracles(report):
    return [hashlib.sha256(canonical({k:r[k] for k in ['config','source','source_error','source_error_type'] if k in r}).encode()).hexdigest() for r in report['records']]


def after_cleanup(out,verifier):
    # Cleanup changes only executable presence. Reuse numerical certificates
    # only after checking every audited input and retained evidence byte.
    before=out/'verification_before_cleanup.json';pre=read(before);cleanup=read(out/'cleanup.json')
    assert pre['passed'] and not pre['after_cleanup'] and cleanup['complete']
    assert pre['verifier_sha256']==sha(verifier)
    assert cleanup['pre_verification_sha256']==sha(before)
    deleted={r['path']:r for r in cleanup['executables']}
    assert set(deleted)==set(pre['executables'])
    for path,r in deleted.items():
        assert not Path(path).exists() and r['sha256']==pre['executables'][path]
        assert r['bytes']==pre['executable_sizes'][path]
    for path,digest in pre['audited_artifacts_sha256'].items():
        if path in deleted:assert deleted[path]['sha256']==digest
        else:assert sha(path)==digest,path
    for path,digest in pre['source_sha256'].items():assert sha(path)==digest,path
    for path,digest in pre['evidence_sha256'].items():assert sha(path)==digest,path
    assert cleanup['recovered_bytes']==sum(r['bytes'] for r in deleted.values())
    result=dict(pre);result.update(after_cleanup=True,pre_cleanup_certificate_sha256=sha(before),cleanup_sha256=sha(out/'cleanup.json'),
        post_cleanup_method='Revalidated all previously audited live inputs, retained evidence, exact executable hashes/sizes and absence; numerical reconstruction certificates reused only with byte-identical evidence')
    result['evidence_sha256']={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_column_mixed.py']}
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Post-cleanup ColumnTransformer verification PASS: all audited inputs/evidence unchanged; controlled executable deletions match hashes and sizes',flush=True)


def independent(records,expected_configurations=29228):
    from compare_union_mixed import fixture,matrices
    from compare_column_mixed import equivalent
    allowed={0,1,2,3,13,14,15,16,17}
    counts=dict(configurations=0,accepted=0,rejected=0,nested=0,sparse_results=0,dense_results=0,long_selectors=0)
    errors={};maximum=0.
    density_error='ColumnTransformer sparse density has zero total size'
    empty_error='ColumnTransformer sparse output requires nonempty branches'
    dense_error='ColumnTransformer sparse stack of dense branches is unsupported'
    names_error='composition output feature names are not unique'
    def dense(v):
        _,n,p,_=v['shape']
        if not v['shape'][0]:return np.asarray(v['data']).reshape(n,p)
        a=np.zeros((n,p))
        for i in range(n):
            for k in range(v['indptr'][i]-1,v['indptr'][i+1]-1):a[i,v['indices'][k]-1]+=v['data'][k]
        return a
    def dd(a):return dict(shape=[0,*a.shape,-1],indptr=[],indices=[],data=a.ravel().tolist())
    def pack(a,layout):
        n,p=a.shape;ptr=[1];col=[];data=[]
        for row in a:
            order=range(p) if layout==0 else range(p-1,-1,-1)
            for j in order:
                if layout==1:col.append(j+1);data.append(row[j])
                elif row[j]!=0:
                    if layout==0:col.append(j+1);data.append(row[j])
                    else:col.extend([j+1,j+1]);data.extend([row[j]/2]*2)
            ptr.append(len(col)+1)
        return dict(shape=[1,n,p,len(col)],indptr=ptr,indices=col,data=data)
    def gather(v,cols):
        if not v['shape'][0]:return dd(dense(v)[:,cols])
        # Independent key->positions map, with NumPy integer argsort tie order.
        mapping={}
        for position in np.argsort(np.asarray(cols,dtype=np.int32)):
            mapping.setdefault(cols[position]+1,[]).append(int(position)+1)
        ptr=[1];indices=[];data=[]
        for i in range(v['shape'][1]):
            for k in range(v['indptr'][i]-1,v['indptr'][i+1]-1):
                for j in mapping.get(v['indices'][k],[]):indices.append(j);data.append(v['data'][k])
            ptr.append(len(indices)+1)
        return dict(shape=[1,v['shape'][1],len(cols),len(indices)],indptr=ptr,indices=indices,data=data)
    def stack(blocks,n,target=None):
        if not blocks:return dd(np.zeros((n,0)))
        if target:
            if any(b['shape'][1]==0 or b['shape'][2]==0 for b in blocks):raise ValueError(empty_error)
            if not any(b['shape'][0] for b in blocks):raise ValueError(dense_error)
        if target is False or (target is None and not any(b['shape'][0] for b in blocks)):
            return dd(np.concatenate([dense(b) for b in blocks],axis=1))
        raw=all(b['shape'][0] for b in blocks);packed=[b if b['shape'][0] else pack(dense(b),0) for b in blocks]
        rows=blocks[0]['shape'][1];width=sum(b['shape'][2] for b in blocks);ptr=[1];col=[];data=[]
        for i in range(rows):
            row=[];offset=0
            for b in packed:
                for k in range(b['indptr'][i]-1,b['indptr'][i+1]-1):row.append((offset+b['indices'][k],b['data'][k]))
                offset+=b['shape'][2]
            if raw:
                col.extend(j for j,x in row);data.extend(x for j,x in row)
            else:
                values={}
                for j,x in row:
                    if j in values:values[j]+=x
                    else:values[j]=x
                for j in sorted(values):col.append(j);data.append(values[j])
            ptr.append(len(col)+1)
        return dict(shape=[1,rows,width,len(col)],indptr=ptr,indices=col,data=data)
    def choose_sparse(blocks,threshold):
        if not any(b['shape'][0] for b in blocks):return False
        total=sum(b['shape'][1]*b['shape'][2] for b in blocks)
        if total==0:raise ValueError(density_error)
        stored=sum(b['shape'][3] if b['shape'][0] else b['shape'][1]*b['shape'][2] for b in blocks)
        return stored/total<threshold
    def make_node(code):
        node=dict(code=code)
        if code==13:node['children']=[make_node(3),make_node(1)]
        if code==14:node['children']=[make_node(1),make_node(3)]
        if code==17:node['children']=[make_node(14),make_node(1)]
        return node
    def run_node(node,x,layout,calls,fit):
        code=node['code'];n=x['shape'][1];p=x['shape'][2]
        if code==0:return None
        if code==1:return {k:list(v) for k,v in x.items()}
        if code==2:calls[0]+=1;return dd(2*dense(x))
        if code==3:
            calls[1]+=1
            if x['shape'][0]:
                v={k:list(v) for k,v in x.items()};v['data']=(np.asarray(v['data'])*3).tolist();return v
            return pack(3*dense(x),layout)
        if code in [15,16]:
            width=0 if code==15 else p
            return dict(shape=[1,n,width,0],indptr=[1]*(n+1),indices=[],data=[])
        if code in [13,17]:return stack([run_node(child,x,layout,calls,fit) for child in node['children']],n)
        if code==14:
            selected=gather(x,[0]);blocks=[run_node(child,selected,layout,calls,fit) for child in node['children']]
            if fit:node['sparse']=choose_sparse(blocks,1.)
            return stack(blocks,n,node['sparse'])
        raise AssertionError(code)
    def node_names(node,input_names):
        code=node['code']
        if code in [1,2,3,15,16]:return input_names.copy()
        if code==13:return ['sparse__'+n for n in input_names]+['original__'+n for n in input_names]
        if code==14:return ['original__'+input_names[0],'sparse__'+input_names[0]]
        if code==17:return ['columns__'+n for n in node_names(node['children'][0],input_names)]+['original__'+n for n in input_names]
        return []
    def selection(c,which):
        mode=c['selection']
        if mode in [0,2]:return [0,2] if which==0 else [1]
        if mode==1:return [3,0,3] if which==0 else [2,0]
        if mode==3:return [3,0] if which==0 else [1]
        if mode==4:return [] if which==0 else [1]
        if mode==5:return []
        return [i%4 for i in range(mode-1000)]
    for record in records:
        c=record['config']
        if any(code not in allowed for code in c['branches']):continue
        counts['configurations']+=1;counts['nested']+=int(any(code in [13,14,17] for code in c['branches']))
        counts['long_selectors']+=int(c['selection']>1000)
        sx,sq=fixture(c);x=matrices(sx) if c['input'] else dd(dense(matrices(sx)))
        q=matrices(sq) if bool(c['input'])^(c['operation']==3) else dd(dense(matrices(sq)))
        cols=[selection(c,0),selection(c,1)];used=set(cols[0]+cols[1]);cols.append([i for i in range(4) if i not in used])
        nodes=[make_node(code) for code in c['branches']];calls=[0,0];outputs=[];slices=[0]*6;names=[];state={}
        def run(v,fit):
            blocks=[];start=0
            for i,(node,indices) in enumerate(zip(nodes,cols)):
                if node['code']==0 or not indices:continue
                b=run_node(node,gather(v,indices),c['layout'],calls,fit)
                if c['weight']:b['data']=(np.asarray(b['data'])*[0.,-2.,.5][i]).tolist()
                blocks.append(b)
                if fit:
                    slices[2*i:2*i+2]=[start,start+b['shape'][2]];start+=b['shape'][2]
                    local=node_names(node,['x'+str(j) for j in indices])
                    names.extend((['a','b','remainder'][i]+'__'+name) if c['verbose'] else name for name in local)
            if fit:state['sparse']=choose_sparse(blocks,c['threshold'])
            return stack(blocks,v['shape'][1],state['sparse'])
        error=None
        try:
            z=run(x,True);width=z['shape'][2]
            if c['operation'] not in [1,3]:outputs.append(z)
            if c['operation']!=2:outputs.append(run(q,False))
            if not c['verbose'] and len(names)!=len(set(names)):raise ValueError(names_error)
        except ValueError as exc:error=str(exc)
        if error:
            assert 'source_error' in record and record['returncode'] and record['native_error_observed'] and record['native_error']==error,c
            errors[error]=errors.get(error,0)+1;counts['rejected']+=1;continue
        assert 'source' in record,c
        value=dict(metadata=[4,width,int(state['sparse']),*calls,2 if c['selection']==3 else 0],slices=slices,names=names,matrices=outputs)
        assert equivalent(value,record['native']),c
        for a,b in zip(outputs,record['native']['matrices']):
            assert np.allclose(a['data'],b['data'],rtol=3e-14,atol=1e-15),c
            maximum=max(maximum,float(np.max(abs(np.asarray(a['data'])-b['data']),initial=0)))
            counts['sparse_results' if a['shape'][0] else 'dense_results']+=1
        counts['accepted']+=1
    assert counts['configurations']==expected_configurations and counts['accepted']==expected_configurations-762 and counts['rejected']==762,counts
    assert sorted(errors.values())==[42,82,126,512],errors
    return dict(counts=counts,errors=errors,max_absolute_data_error=maximum,
        method='Independent row-list column gathers and stacking, stored-density decisions, recursive state, output indices, names, callback/selector traces; NumPy key argsort and shared fixtures only; no sklearn estimators or SciPy slicing/hstack')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--after-cleanup',action='store_true');a=ap.parse_args()
    root=Path(__file__).resolve().parents[1];out=root/'validation/results/column_mixed'
    if a.after_cleanup:
        after_cleanup(out,__file__);return
    cleanup=read(out/'cleanup.json') if a.after_cleanup else None
    deleted={r['path']:r for r in cleanup['executables']} if cleanup else {};binaries={};audited={}
    if cleanup:assert cleanup['complete']
    def artifact(path,digest):
        if path in audited:assert audited[path]==digest,path
        audited[path]=digest
        if path in deleted:assert not Path(path).exists() and deleted[path]['sha256']==digest,path
        else:assert sha(path)==digest,path
    package=read(out/'package.json');assert package['passed'] and package['returncode']==0
    for path,digest in package['inputs_sha256'].items():artifact(path,digest)
    assert sha(out/'package.log')==package['log_sha256']
    for path,digest in package['binaries_sha256'].items():binaries[path]=digest;artifact(path,digest)
    snapshot=read(out/'snapshot.json');assert len(snapshot)==290
    for path,r in snapshot.items():artifact(path,r['sha256']);artifact(r['copy'],r['sha256'])
    for path,r in read(out/'consumer_artifacts.json').items():artifact(path,r['sha256']);artifact(r['copy'],r['sha256'])
    symbols=read(out/'package_symbols.json');assert symbols['verified'] and sha(symbols['archive'])==symbols['archive_sha256']
    original=read(out/'attempt1/oracles.json');original_hashes=oracles(original);assert len(original_hashes)==30504
    for relative,copy in [('src/sklearn_feature_composition.f90','sklearn_feature_composition.f90'),('app/reference_column_mixed_driver.f90','reference_column_mixed_driver.f90'),('validation/compare_column_mixed.py','compare_column_mixed.py')]:
        assert sha(out/'attempt1'/copy)==original['inputs_sha256'][str((root/relative).resolve())]
    for path,digest in original['inputs_sha256'].items():
        if Path(path).parent==Path((out/'workspace.txt').read_text().strip()):artifact(path,digest)
    del original;gc.collect()
    corrected=read(out/'diagnostic_corrected.json');assert not corrected['failures'] and oracles(corrected)==original_hashes
    for path,digest in corrected['inputs_sha256'].items():
        if Path(path).parent==Path((out/'workspace.txt').read_text().strip()):artifact(path,digest)
    del corrected;gc.collect()
    boundaries=read(out/'density_boundaries.json');assert boundaries['passed'] and len(boundaries['records'])==20
    for path,digest in boundaries['inputs_sha256'].items():artifact(path,digest)
    expanded=original_hashes+oracles(boundaries);assert len(expanded)==30524
    assert read(out/'source_stability.json')['verified']
    probe=read(out/'independent_source_probe.json');assert probe['max_absolute_data_error']==0 and probe['counts']['configurations']==29208
    assert probe['source_oracles_sha256']==sha(out/'attempt1/oracles.json')
    probe=read(out/'independent_native_probe.json');assert probe['max_absolute_data_error']==0 and probe['counts']['configurations']==29208
    assert probe['native_report_sha256']==sha(out/'diagnostic_corrected.json')
    nonfinite=read(out/'nonfinite_probe.json');assert nonfinite['passed'] and nonfinite['configurations']==48
    from compare_column_mixed import equivalent as column_equivalent
    assert all(column_equivalent(r['source'],r['native']) for r in nonfinite['records'])
    nonfinite_oracles=oracles(nonfinite)
    for path,digest in nonfinite['inputs_sha256'].items():artifact(path,digest)
    baseline=root/'validation/results/union_mixed'
    old_union=oracles(read(baseline/'checked_union_mixed.json'))
    old_mixed=oracles(read(baseline/'checked_mixed.json'))
    old_csr=oracles(read(baseline/'checked_csr.json'))
    assert read(out/'profiles_terminal.json')==[dict(profile=p,returncode=0) for p in ['checked','optimized']]
    from verify_union_mixed import independent as union_independent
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
        assert len(data['native'])==18 and all(r['returncode']==0 for r in data['native'])
        assert len(data['guards'])==24 and all(r['returncode'] and r['expected'] in r['stdout'] and not any(s in r['stderr'] for s in ['SIGFPE','SIGSEGV','Fortran runtime error']) for r in data['guards'])
        for r in data['binaries'].values():
            binaries[r['path']]=r['sha256'];artifact(r['path'],r['sha256'])
            if cleanup:assert deleted[r['path']]['bytes']==r['bytes']
        suites={};certificates={}
        for key,r in data['audits'].items():
            assert r['returncode']==0 and sha(r['path'])==r['sha256'];report=read(r['path'])
            if key in ['column_mixed','union_mixed','mixed','csr']:
                assert not report['failures']
                for path,digest in report['inputs_sha256'].items():artifact(path,digest)
                if key=='column_mixed':
                    assert report['configurations']==30524 and oracles(report)==expanded
                    assert report['rtol']==3e-11 and report['atol']==1e-13
                    errors=[v for v in report['records'] if 'source_error' in v];assert len(errors)==822;families={}
                    for v in errors:
                        text=v['source_error'];kind=v['source_error_type']
                        if kind=='ZeroDivisionError':expected='ColumnTransformer sparse density has zero total size'
                        elif 'not unique' in text:expected='composition output feature names are not unique'
                        elif text=='blocks must be 2-D' or ('could not broadcast input array' in text and 'into shape (3,)' in text):expected='ColumnTransformer sparse stack of dense branches is unsupported'
                        elif 'No feature in X meets' in text:expected='no feature meets variance threshold'
                        elif 'could not broadcast input array' in text:expected='RobustScaler source sparse column has more stored entries than rows' if 6 in v['config']['branches'] else 'QuantileTransformer stored column exceeds padded sample size'
                        else:
                            assert 'For a sparse output, all columns should' in text;expected='ColumnTransformer sparse output requires nonempty branches'
                        assert v['returncode'] and v['native_error_observed'] and v['native_error']==expected and expected in v['stdout']
                        families[expected]=families.get(expected,0)+1
                    assert sorted(families.values())==[12,24,24,42,82,126,512]
                    certificates[key]=independent(report['records']);certificates[key]['all_rejection_families']=families
                elif key=='union_mixed':
                    assert report['configurations']==11376 and oracles(report)==old_union
                    assert report['rtol']==3e-11 and report['atol']==1e-13
                    certificates[key]=union_independent(report['records'])
                elif key=='mixed':
                    assert report['configurations']==6480 and oracles(report)==old_mixed
                    assert report['rtol']==3e-14 and report['atol']==1e-15
                    certificates[key]=mixed_independent(report['records'])
                else:
                    assert report['configurations']==12672 and oracles(report)==old_csr
                    assert report['rtol']==2e-14 and report['atol']==1e-15
                    certificates[key]=csr_independent(report['records'])
            else:
                assert all(c['passed'] for c in report['checks']);suites[key]=dict(fixtures=report['fixtures'],groups=len(report['checks']))
            del report;gc.collect()
        peaks={}
        for key,program in [('memory','test_column_mixed'),('union_memory','test_union_mixed')]:
            memory=read(data[key]['path']);assert sha(data[key]['path'])==data[key]['sha256'] and memory['passed']
            assert memory['executable_sha256']==data['binaries'][program]['sha256'];peaks[key]=memory['peak_working_set_bytes']
        nonfinite=read(out/(profile+'_nonfinite.json'));assert nonfinite['passed'] and nonfinite['configurations']==48 and oracles(nonfinite)==nonfinite_oracles
        assert all(column_equivalent(r['source'],r['native']) for r in nonfinite['records'])
        for path,digest in nonfinite['inputs_sha256'].items():artifact(path,digest)
        assert nonfinite['inputs_sha256'][data['binaries']['reference_column_mixed_driver']['path']]==data['binaries']['reference_column_mixed_driver']['sha256']
        summary[profile]=dict(native_programs=18,guards=24,certificates=certificates,legacy=suites,peak_working_set_bytes=peaks,nonfinite_configurations=48)
    diagnostics=read(out/'diagnostic_binaries.json');assert len(diagnostics)==5
    work=Path((out/'workspace.txt').read_text().strip()).resolve()
    actual={p.name for p in work.glob('*.exe')} if not cleanup else {Path(p).name for p in deleted if Path(p).parent==work}
    assert actual=={Path(p).name for p in diagnostics}
    for path,r in diagnostics.items():
        binaries[path]=r['sha256'];artifact(path,r['sha256'])
        if cleanup:assert deleted[path]['bytes']==r['bytes']
    assert read(out/'preliminary_guards.json')['passed']
    unchanged=[];source_hashes={}
    for path in subprocess.run(['git','ls-files','src'],cwd=root,capture_output=True,text=True,check=True).stdout.splitlines():
        source_hashes[str((root/path).resolve())]=sha(root/path)
        if path=='src/sklearn_feature_composition.f90':continue
        old=subprocess.run(['git','show','617d511:'+path],cwd=root,capture_output=True,check=True).stdout
        assert old.replace(b'\r\n',b'\n')==(root/path).read_bytes().replace(b'\r\n',b'\n'),path
        unchanged.append(path)
    assert len(unchanged)==286
    if cleanup:assert set(deleted)==set(binaries)
    evidence={str(p.resolve()):sha(p) for p in out.rglob('*') if p.is_file() and p.name not in ['verification.json','pending_verify_column_mixed.py']}
    (out/'verification.json').write_text(json.dumps(dict(passed=True,after_cleanup=a.after_cleanup,profiles=summary,
        snapshot_files=290,baseline='617d511',unchanged_native_sources=unchanged,source_sha256=source_hashes,
        executables=binaries,executable_sizes={p:Path(p).stat().st_size for p in binaries},audited_artifacts_sha256=audited,
        evidence_sha256=evidence,verifier_sha256=sha(__file__)),indent=2)+'\n')
    print('Mixed ColumnTransformer verification PASS: stable 30524/11376/6480/12672 Source configurations, independent storage graphs, package/profile hashes and 286 unchanged native sources',flush=True)


if __name__=='__main__':main()
