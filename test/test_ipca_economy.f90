program test_ipca_economy
 use sklearn_common,only:dp,require
 use sklearn_incremental_pca,only:incremental_pca
 use sklearn_csc,only:csc_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 type(incremental_pca)::model
 real(dp)::x(6,11),single(1,3),cancellation(8,1)
 real(dp),allocatable::z(:,:),eye(:,:),back(:,:)
 integer::i,j
 do j=1,11
  do i=1,6
   x(i,j)=sin(.21_dp*i*j)+.3_dp*i
  end do
 end do
 model%n_components=2;call model%partial_fit(x(:4,:));call model%partial_fit(x(5:,:))
 eye=matmul(model%components_,transpose(model%components_));eye(1,1)=eye(1,1)-1;eye(2,2)=eye(2,2)-1
 call require(maxval(abs(eye))<1.e-12_dp,'wide economy update directions orthonormal')
 model=incremental_pca();model%n_components=3;x=3
 call model%partial_fit(x(:4,:));call model%partial_fit(x(5:,:))
 call require(all(model%var_==0).and.all(ieee_is_nan(model%explained_variance_ratio_)),'constant updates retain Source undefined ratios')
 eye=matmul(model%components_,transpose(model%components_))
 do i=1,3
  eye(i,i)=eye(i,i)-1
 end do
 call require(maxval(abs(eye))<1.e-12_dp,'zero directions remain orthonormal after repeated updates')
 model=incremental_pca();model%n_components=1;model%whiten=.true.;single=2
 call model%partial_fit(single);z=model%transform(single)
 call require(all(ieee_is_nan(z)),'singleton whitening is undefined')
 back=model%inverse_transform(z);call require(all(ieee_is_nan(back)),'inverse accepts undefined coordinates')
 back=model%inverse_transform(z(:0,:));call require(all(shape(back)==[0,3]),'empty inverse batch')
 cancellation(:,1)=[1.e16_dp,1._dp,1._dp,1._dp,-1.e16_dp,1._dp,1._dp,1._dp]
 model=incremental_pca();call model%partial_fit(cancellation)
 call require(model%mean_(1)==.5_dp,'contiguous feature mean uses NumPy pairwise order')
 model=incremental_pca();model%n_components=1;model%batch_size=8
 call model%fit(spread(cancellation(:,1),2,2))
 call require(all(model%mean_==.375_dp),'C-layout dense means retain Source strided reduction')
 call model%fit(csc_from_dense(spread(cancellation(:,1),2,2)))
 call require(all(model%mean_==.5_dp),'CSC column-layout means use pairwise reductions')
 print *, 'IncrementalPCA economy updates, null axes, singleton inverse and pairwise mean: PASS'
end program
