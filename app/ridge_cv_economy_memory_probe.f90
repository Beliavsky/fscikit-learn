program ridge_cv_economy_memory_probe
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  integer,parameter::n=8,p=32768
  type(ridge_cv)::model
  real(dp),allocatable::x(:,:),y(:),w(:),prediction(:)
  integer::i,j,intercept
  allocate(x(n,p),y(n),w(n))
  do j=1,p
    do i=1,n;x(i,j)=sin(real(11*i+7*j,dp))*.1_dp;end do
  end do
  do i=1,n;y(i)=sin(real(i,dp))+i/3._dp;w(i)=.5_dp+i/8._dp;end do
  model%alphas=[.1_dp,1._dp,10._dp];model%gcv_mode='svd';model%store_cv_results=.true.
  do intercept=0,1
    model%fit_intercept=intercept==1;call model%fit(x,y,w)
    prediction=model%predict(x)
    call require(all(ieee_is_finite(prediction)).and.all(ieee_is_finite(model%coef_)),'wide economy RidgeCV finite fit')
    call require(all(ieee_is_finite(model%cv_results_)).and.size(model%coef_)==p,'wide RidgeCV results and coefficients')
  end do
  print *,'Wide forced-SVD RidgeCV: PASS'
end program
