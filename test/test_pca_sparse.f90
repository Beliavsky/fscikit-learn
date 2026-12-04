program test_pca_sparse
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:pca
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  type(pca)::model,dense,covariance,white,copied,negative,rank_one
  type(csr_matrix)::x,original,zero
  real(dp)::data(96,8),rank_data(96,8)
  real(dp),allocatable::z(:,:),query(:,:),reference(:,:),variance(:),precision(:,:),scores(:)
  logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
  integer::i,j
  integer::seed_size
  integer,allocatable::seed_before(:),seed_after(:)
  do j=1,8
    do i=1,96
      data(i,j)=0
      if(mod(i+j,3)==0)data(i,j)=sin(real(i*j,dp))+.2_dp*j
    end do
  end do
  x=csr_from_dense(data);original=x
  call random_seed(size=seed_size);allocate(seed_before(seed_size),seed_after(seed_size))
  call random_seed(get=seed_before)
  model%svd_solver='auto';model%random_state=7
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call model%fit(x)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'sparse PCA fit preserves IEEE state')
  call require(model%fit_svd_solver_=='arpack'.and.model%n_components_==7,'sparse auto and default component count')
  call require(model%n_features_in_==8.and.model%n_samples_==96,'sparse PCA fitted dimensions')
  call require(all(x%data==original%data).and.all(x%indices==original%indices).and. &
    all(x%indptr==original%indptr),'sparse PCA preserves raw input storage')
  call random_seed(get=seed_after)
  call require(all(seed_before==seed_after),'sparse PCA leaves the Fortran global RNG unchanged')
  model%n_components=3;z=model%fit_transform(x);copied=model
  query=model%transform(x);reference=model%transform(data)
  call require(maxval(abs(z-query))<2.e-11_dp,'ARPACK fit-transform agrees with centered projection')
  call require(maxval(abs(query-reference))<2.e-12_dp,'dense and CSR query projection')
  reference=model%inverse_transform(csr_from_dense(query))
  call require(maxval(abs(reference-model%inverse_transform(query)))<2.e-12_dp,'dense and CSR inverse projection')
  dense%svd_solver='arpack';dense%n_components=3;dense%random_state=7
  reference=dense%fit_transform(data)
  call require(maxval(abs(model%explained_variance_-dense%explained_variance_))<2.e-11_dp,'dense and sparse ARPACK spectra')
  call require(maxval(abs(z-reference))<2.e-10_dp,'dense and sparse ARPACK components')
  covariance%svd_solver='covariance_eigh';covariance%n_components=3
  call covariance%fit(x)
  call require(maxval(abs(covariance%explained_variance_-model%explained_variance_))<2.e-11_dp, &
    'CSR covariance and ARPACK agree')
  covariance%dimension_mode='variance';covariance%variance_fraction=.8_dp
  call covariance%fit(x)
  call require(sum(covariance%explained_variance_ratio_)>.8_dp,'CSR variance-fraction selection')
  white=copied;white%whiten=.true.;z=white%fit_transform(x)
  variance=sum(z*z,dim=1)/95
  call require(maxval(abs(variance-1))<2.e-12_dp,'sparse ARPACK fit-transform whitening')
  call require(maxval(abs(sum(z,dim=1)))<2.e-10_dp,'sparse ARPACK fitted scores are centered')
  zero=csr_from_dense(data*0);covariance%dimension_mode='count';covariance%n_components=2
  call covariance%fit(zero)
  call require(all(covariance%explained_variance_==0).and.all(ieee_is_nan(covariance%explained_variance_ratio_)), &
    'zero sparse covariance retains Source undefined variance ratios')
  reference=copied%transform(x)
  call require(size(reference,2)==3,'copied PCA model owns fitted state')
  negative%components_=reshape([1._dp,0._dp,0._dp,1._dp,0._dp,0._dp],[2,3])
  negative%mean_=[0._dp,0._dp,0._dp];negative%explained_variance_=[2._dp,1._dp]
  negative%noise_variance_=-.25_dp;negative%n_components_=2
  precision=negative%get_precision()
  call require(abs(precision(1,1)-.5_dp)<1.e-14_dp.and.abs(precision(2,2)-1)<1.e-14_dp.and. &
    abs(precision(3,3)+4)<1.e-14_dp,'Source algebraic negative-noise precision')
  scores=negative%score_samples(reshape([0._dp,0._dp,0._dp],[1,3]))
  call require(.not.ieee_is_finite(scores(1)).and.scores(1)<0,'negative determinant gives Source negative-infinite score')
  negative%components_=reshape([1._dp,0._dp,0._dp,1._dp,0._dp,0._dp,0._dp,0._dp],[2,4])
  negative%mean_=[0._dp,0._dp,0._dp,0._dp]
  scores=negative%score_samples(reshape([0._dp,0._dp,0._dp,0._dp],[1,4]))
  call require(abs(scores(1)+.5_dp*(4*log(2*acos(-1._dp))-log(8._dp)))<1.e-14_dp, &
    'positive determinant retains Source finite algebraic score')
  rank_data=0;rank_data(:,1)=data(:,1);rank_one=white
  z=rank_one%fit_transform(csr_from_dense(rank_data))
  call require(maxval(abs(matmul(transpose(z),z)/95-reshape( &
    [1._dp,0._dp,0._dp,0._dp,1._dp,0._dp,0._dp,0._dp,1._dp],[3,3])))<2.e-12_dp, &
    'rank-deficient ARPACK whitening completes a thin orthonormal left basis')
  print *,'Dense/CSR PCA ARPACK and covariance routes: PASS'
end program
