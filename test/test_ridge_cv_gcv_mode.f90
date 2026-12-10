program test_ridge_cv_gcv_mode
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  implicit none
  type(ridge_cv)::reference,model
  type(csr_matrix)::rows
  type(csc_matrix)::columns
  real(dp),allocatable::x(:,:),y(:,:),w(:),prediction(:,:),expected(:,:)
  character(8)::modes(3)=[character(8)::'auto','svd','eigen']
  integer::shape_id,n,p,i,k,m
  do shape_id=1,2
    n=18;p=3
    if(shape_id==2)then;n=6;p=10;endif
    allocate(x(n,p),y(n,2),w(n))
    do i=1,n
      do k=1,p
        x(i,k)=sin(real(i*k,dp))
        if(mod(i+k,3)==0)x(i,k)=0
      enddo
      y(i,:)=[2*x(i,1)-x(i,2),cos(2*real(i,dp))];w(i)=.5_dp+real(i,dp)/n
    enddo
    rows=csr_from_dense(x);columns=csc_from_dense(x)
    reference=ridge_cv();reference%store_cv_results=.true.;call reference%fit(x,y,w)
    expected=reference%predict_matrix(x)
    do m=1,3
      model=ridge_cv();model%gcv_mode=modes(m);model%store_cv_results=.true.
      call model%fit(x,y,w);prediction=model%predict_matrix(x)
      call require(model%alpha_==reference%alpha_,'dense GCV mode selects equivalent alpha')
      call require(maxval(abs(prediction-expected))<1.e-9_dp,'dense GCV mode predictions')
      call require(maxval(abs(model%cv_results_multi_-reference%cv_results_multi_))<1.e-8_dp,'dense GCV stored errors')
      call model%fit(rows,y,w);prediction=model%predict_matrix(rows)
      call require(maxval(abs(prediction-expected))<1.e-9_dp,'CSR GCV mode predictions')
      call model%fit(columns,y,w);prediction=model%predict_matrix(columns)
      call require(maxval(abs(prediction-expected))<1.e-9_dp,'CSC GCV mode predictions')
    enddo
    model%gcv_mode='eigen';model%cv=3;model%store_cv_results=.false.;call model%fit(x,y,w)
    reference%gcv_mode='svd';reference%cv=3;reference%store_cv_results=.false.;call reference%fit(x,y,w)
    call require(all(model%cv_scores_==reference%cv_scores_),'explicit CV ignores valid GCV mode')
    deallocate(x,y,w)
  enddo
  model=ridge_cv();model%fit_intercept=.false.
  call model%fit(reshape([-.7282700835459884_dp,-.0918507066834511_dp],[1,2]),[-.45347567567191505_dp],2._dp)
  call require(model%alpha_==.1_dp,'one-row weighted Gram alpha regression')
  call require(maxval(abs(model%coef_-[.5608780410400838_dp,.07073892721491726_dp]))<1.e-12_dp,'one-row Gram coefficients')
  print *,'RidgeCV auto/svd/eigen modes, dense/CSR/CSC, stored errors and explicit-CV controls passed'
end program
