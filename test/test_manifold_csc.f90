program test_manifold_csc
 use sklearn_common,only:dp,require
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_csr,csr_from_csc
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use sklearn_kernel_pca,only:kernel_pca
 use sklearn_manifold,only:isomap
 use sklearn_tsne,only:tsne
 use sklearn_spectral,only:spectral_embedding
 use sklearn_cluster,only:spectral_clustering
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
 implicit none
 type(csc_matrix)::x,wide
 type(csr_matrix)::rows
 type(kernel_pca)::kp,kq
 type(isomap)::im,iq
 type(tsne)::ts,tq
 type(spectral_embedding)::se,sq
 type(spectral_clustering)::sc,cq
 type(legacy_random_state)::rng,control
 real(dp)::values(13)
 real(dp),allocatable::z(:,:),want(:,:)
 integer,allocatable::labels(:),expected(:)
 integer::i
 character(32)::guard
 call get_command_argument(1,guard)
 if(guard=='memory')then
  rows=csr_from_arrays(64,200000,[(i,i=1,65)],[(i,i=1,64)],[(1._dp,i=1,64)])
  wide=csc_from_csr(rows);kp%n_components=2;kp%eigen_solver='dense';kp%kernel='rbf';kp%gamma=.4_dp
  z=kp%fit_transform(wide);want=kp%transform(wide)
  call require(all(shape(z)==[64,2]).and.maxval(abs(z-want))<1.e-8_dp,'wide CSC KernelPCA fit/query')
  print *,'CSC manifold fitting without dense feature table';stop
 end if
 values=[.2_dp,.8_dp,.4_dp,.6_dp,.7_dp,.3_dp,.5_dp,.5_dp,.9_dp,.1_dp,.1_dp,.9_dp,ieee_value(0._dp,ieee_quiet_nan)]
 x=csc_from_arrays(6,2,[1,7,13],[6,4,2,5,3,1,5,3,1,6,4,2,1],values);rows=csr_from_csc(x)
 call rng%seed(42);control=rng
 kp%n_components=2;kp%kernel='rbf';kp%gamma=.4_dp;kp%eigen_solver='arpack';kq=kp
 z=kp%fit_transform(x,rng);want=kq%fit_transform(rows,control)
 call require(maxval(abs(z-want))==0._dp,'CSC KernelPCA exact CSR adapter equivalence')
 z=kp%transform(x);want=kq%transform(rows);call require(all(z==want),'CSC KernelPCA query')
 im%n_neighbors=2;im%eigen_solver='dense';iq=im
 z=im%fit_transform(x,rng);want=iq%fit_transform(rows,control)
 call require(all(z==want),'CSC Isomap fit/map');z=im%transform(x);want=iq%transform(rows);call require(all(z==want),'CSC Isomap query')
 ts%init='random';ts%perplexity=1.5_dp;ts%max_iter=300;ts%early_exaggeration=1;ts%learning_rate=.1_dp;ts%min_grad_norm=1;tq=ts
 z=ts%fit_transform(x,random_state=rng);want=tq%fit_transform(rows,random_state=control);call require(all(z==want),'CSC t-SNE map')
 se%affinity='rbf';se%gamma=.4_dp;se%eigen_solver='arpack';sq=se
 z=se%fit_transform(x,rng);want=sq%fit_transform(rows,control);call require(all(z==want),'CSC SpectralEmbedding map')
 sc%affinity='rbf';sc%gamma=.4_dp;sc%n_clusters=2;sc%n_init=2;sc%eigen_solver='arpack';cq=sc
 labels=sc%fit_predict(x,rng);expected=cq%fit_predict(rows,control);call require(all(labels==expected),'CSC SpectralClustering fit/predict')
 call require(rng%raw_uint32()==control%raw_uint32(),'CSC adapters preserve shared RNG consumption')
 call require(all(x%indices==[6,4,2,5,3,1,5,3,1,6,4,2,1]).and.ieee_is_nan(x%data(13)),'CSC caller storage and padding unchanged')
 print *,'CSC KernelPCA/Isomap/t-SNE/SpectralEmbedding/SpectralClustering and RNG PASS'
end program
