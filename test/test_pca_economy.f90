program test_pca_economy
 use sklearn_common,only:dp,require
 use sklearn_decomposition,only:pca
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 type(pca)::model,refit
 real(dp)::x(13,5),zero(7,12),one(1,3)
 real(dp),allocatable::z(:,:),eye(:,:),back(:,:)
 integer::i,j
 do j=1,5
  do i=1,13
   x(i,j)=sin(.13_dp*i*j)+cos(.31_dp*(i+j))
  end do
 end do
 z=model%fit_transform(x);back=model%inverse_transform(z)
 call require(maxval(abs(back-x))<1.e-12_dp,'economy PCA reconstructs all retained directions')
 refit=model;call refit%fit(x)
 call require(all(refit%components_==model%components_),'fit and fit_transform use identical factors')
 zero=0;model%n_components=6;model%whiten=.true.;z=model%fit_transform(zero)
 eye=matmul(transpose(z),z)/6
 do i=1,6
  eye(i,i)=eye(i,i)-1
 end do
 call require(maxval(abs(eye))<1.e-12_dp,'full whitened fit_transform retains orthonormal zero axes')
 call require(all(ieee_is_nan(model%explained_variance_ratio_)),'zero variance ratios follow Source NaNs')
 back=model%transform(zero)
 call require(all(back==0),'separate transform of zero data remains zero')
 model%dimension_mode='zero';z=model%fit_transform(zero)
 call require(all(shape(z)==[7,0]).and.all(shape(model%components_)==[0,12]),'empty economy slices')
 model%dimension_mode='count';model%n_components=0;one=3;z=model%fit_transform(one)
 call require(all(shape(z)==[1,1]).and.all(z==0),'one-row full PCA fit_transform')
 call require(all(ieee_is_nan(model%explained_variance_)),'one-row variances are undefined')
 back=model%transform(one)
 call require(all(ieee_is_nan(back)),'one-row whitening transforms propagate NaNs without traps')
 back=model%inverse_transform(back)
 call require(all(ieee_is_nan(back)),'inverse accepts undefined whitened coordinates')
 back=model%inverse_transform(z(:0,:))
 call require(all(shape(back)==[0,3]),'Source inverse accepts empty batches')
 model%svd_solver='randomized';model%n_components=3;z=model%fit_transform(zero)
 call require(all(ieee_is_nan(model%explained_variance_ratio_)),'randomized zero variance ratios')
 print *, 'PCA economy full factors, null whitening, refits and one-row fits: PASS'
end program
