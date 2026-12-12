"""Independent checks for modified-LLE median/cumulative-spectrum cutoff ties."""
from pathlib import Path
import subprocess
import numpy as np
from scipy.linalg import eigh
from sklearn.neighbors import NearestNeighbors
from sklearn.manifold import _locally_linear as source
from compare_lle_variants import source_alignment,nullity_parameters,assemble_modified,cutoff_certificate

def certify(cfg,x,q,z,projection,actual_error,source_matrix,executable,out):
    n,p= x.shape;k=cfg['k'];d=cfg['d']
    path=out/'cutoff_input.txt';output=out/'cutoff_native.txt'
    path.write_text(f'{n} {p} {k} {d} 2 0.0001 1e-12 {cfg["reg"]}\n'+''.join(' '.join(format(v,'.17g') for v in row)+'\n' for row in np.vstack([x,q])))
    run=subprocess.run([str(executable.resolve()),str(path.resolve()),str(output.resolve())],capture_output=True,text=True)
    assert run.returncode==0,run.stdout+run.stderr
    actual={}
    for line in output.read_text().splitlines():
        name,*values=line.split();actual[name]=np.array(values,float)
    neighbors=NearestNeighbors(n_neighbors=k+1,algorithm='brute').fit(x).kneighbors(x,return_distance=False)[:,1:]
    np.testing.assert_array_equal(actual['neighbors'].reshape(n,k).astype(int)-1,neighbors)
    native_matrix=actual['alignment'].reshape(n,n);native_values=actual['spectrum'].reshape(n,min(k,p))
    native_v=np.array([actual[f'basis_{i+1}'].reshape(k,k) for i in range(n)])
    native_sizes=actual['nullity'].astype(int);native_eta=actual['eta'][0]
    source_cfg=dict(cfg,hessian_tol=1e-4,modified_tol=1e-12)
    _,_,source_values=source_alignment(x,source_cfg)
    source_sizes,source_eta,_=nullity_parameters(source_values,d,k)
    assert not np.array_equal(native_sizes,source_sizes),'no cutoff branch change to certify'
    certificate=cutoff_certificate(native_values,source_values,native_sizes,source_sizes,native_eta,source_eta,d,k)
    assembled,regularized=assemble_modified(native_v,native_values,native_sizes,1e-12,neighbors)
    np.testing.assert_allclose(native_matrix,assembled,atol=3e-8,rtol=3e-8)
    np.testing.assert_allclose(actual['regularized'].reshape(n,k),regularized,atol=3e-8,rtol=3e-8)
    largest_residual=0.
    for i in range(n):
        local=x[neighbors[i]]-x[i];cov=local@local.T;basis=native_v[i];ev=np.r_[native_values[i],np.zeros(k-native_values.shape[1])]
        np.testing.assert_allclose(basis.T@basis,np.eye(k),atol=3e-8,rtol=3e-8)
        residual=float(np.max(abs(cov@basis-basis*ev)));largest_residual=max(largest_residual,residual)
        assert residual<3e-8*max(1,float(np.max(abs(cov))))
    counterfactual,_=assemble_modified(native_v,native_values,source_sizes,1e-12,neighbors)
    np.testing.assert_allclose(counterfactual,source_matrix,atol=3e-7,rtol=3e-7)
    np.testing.assert_allclose(z.T@z,np.eye(d),atol=3e-9,rtol=3e-9)
    scale=max(1,float(np.max(abs(native_matrix))))
    residual=float(np.max(abs(native_matrix@z-z@(z.T@native_matrix@z))))
    assert residual<3e-8*scale
    spectrum=eigh(native_matrix,eigvals_only=True);energy=float(np.trace(z.T@native_matrix@z));wanted=float(spectrum[1:d+1].sum())
    np.testing.assert_allclose([energy,actual_error],[wanted,wanted],atol=3e-8*scale,rtol=3e-8)
    query_neighbors=NearestNeighbors(n_neighbors=k,algorithm='brute').fit(x).kneighbors(q,return_distance=False)
    expected=np.einsum('ij,ijk->ik',source.barycenter_weights(q,x,query_neighbors,reg=cfg['reg']),z[query_neighbors])
    np.testing.assert_allclose(projection,expected,atol=3e-8,rtol=3e-8)
    # Negative controls reject an unrelated branch jump, wrong alignment and wrong query.
    wrong=native_sizes.copy();base=k-native_values.shape[1];wrong[0]=k-1 if wrong[0]!=k-1 else base
    try:cutoff_certificate(native_values,source_values,wrong,source_sizes,native_eta,source_eta,d,k)
    except (AssertionError,IndexError):pass
    else:raise AssertionError('cutoff certificate accepted a distant branch change')
    try:np.testing.assert_allclose(native_matrix+.01*np.eye(n),assembled,atol=3e-8,rtol=3e-8)
    except AssertionError:pass
    else:raise AssertionError('cutoff certificate accepted a wrong alignment')
    try:np.testing.assert_allclose(projection+.01,expected,atol=3e-8,rtol=3e-8)
    except AssertionError:pass
    else:raise AssertionError('cutoff certificate accepted a wrong query')
    certificate.update(kind='modified_adaptive_nullity_roundoff',source_size_alignment_error=float(np.max(abs(counterfactual-source_matrix))),native_frame_alignment_error=float(np.max(abs(assembled-native_matrix))),max_local_eigenpair_residual=largest_residual,max_global_eigenpair_residual=residual,energy_error=abs(energy-wanted),reported_energy_error=abs(actual_error-wanted),query_projection_error=float(np.max(abs(projection-expected))),negative_controls=['distant branch jump','wrong alignment','wrong query'])
    return certificate
