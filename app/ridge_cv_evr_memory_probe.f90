program ridge_cv_evr_memory_probe
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(ridge_cv)::model
  type(csr_matrix)::x
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:),y(:),w(:),prediction(:)
  integer::i,n,p,route
  do route=0,1
    n=128;p=200000
    if(route==1)then
      n=200000;p=4
    end if
    allocate(ptr(n+1),cols(n),data(n),y(n),w(n))
    do i=1,n
      ptr(i)=i;cols(i)=modulo(997*i,p)+1;data(i)=1
      y(i)=sin(real(i,dp))+.3_dp;w(i)=.5_dp+real(i,dp)/n
    end do
    ptr(n+1)=n+1;x=csr_from_arrays(n,p,ptr,cols,data)
    model%gcv_mode='eigen';if(route==1)model%gcv_mode='svd'
    model%alphas=[.1_dp,1._dp,10._dp];model%store_cv_results=.true.
    call model%fit(x,y,w);prediction=model%predict(x)
    call require(all(ieee_is_finite(prediction)).and.all(ieee_is_finite(model%coef_)),'large sparse EVR finite coefficients')
    call require(all(ieee_is_finite(model%cv_results_)).and.size(model%coef_)==p,'large sparse EVR results and dimensions')
    deallocate(ptr,cols,data,y,w,prediction)
  end do
  print *,'Large Gram/covariance EVR RidgeCV: PASS'
end program
