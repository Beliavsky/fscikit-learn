program test_ridge_cv_csc
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_dense,csr_from_csc
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_nan
  implicit none
  type(ridge_cv)::model,reference
  type(csc_matrix)::x,duplicate
  type(csr_matrix)::rows
  real(dp)::a(12,3),y(12,2),w(12),score
  real(dp),allocatable::prediction(:,:),expected(:,:),v(:),r(:)
  integer::i
  do i=1,12
    a(i,:)=[real(mod(i,3),dp),sin(real(i,dp)),0._dp]
    y(i,:)=[2*a(i,1)-a(i,2),cos(2*real(i,dp))];w(i)=.5_dp+real(i,dp)/12
  enddo
  x=csc_from_dense(a);rows=csr_from_csc(x)
  model%store_cv_results=.true.;reference%store_cv_results=.true.
  model%select_alpha_per_target=.true.;reference%select_alpha_per_target=.true.
  call model%fit(x,y,sample_weight=w);call reference%fit(rows,y,w)
  call require(all(model%alphas_selected_==reference%alphas_selected_),'CSC independent target penalties')
  prediction=model%predict_matrix(x);expected=reference%predict_matrix(rows)
  call require(all(prediction==expected),'CSC prediction matches CSR')
  call require(all(model%cv_results_multi_==reference%cv_results_multi_),'CSC stored LOO tensors')
  call require(model%score(x,y,w)==reference%score(rows,y,w),'CSC weighted matrix R2')
  call require(model%score(x,y)==reference%score(rows,y),'CSC unweighted matrix R2')
  call model%fit(x,y,2._dp);call reference%fit(rows,y,2._dp)
  call require(all(model%alphas_selected_==reference%alphas_selected_),'CSC scalar-weight matrix fit')
  model%select_alpha_per_target=.false.;reference%select_alpha_per_target=.false.
  call model%fit(x,y(:,1));call reference%fit(rows,y(:,1))
  v=model%predict(x);r=reference%predict(rows)
  call require(all(v==r),'CSC vector prediction')
  call require(model%score(x,y(:,1),w)==reference%score(rows,y(:,1),w),'CSC weighted vector R2')
  call model%fit(x,y(:,1),2._dp);call reference%fit(rows,y(:,1),2._dp)
  call require(model%alpha_==reference%alpha_,'CSC scalar-weight vector fit')
  model%cv=3;model%store_cv_results=.false.;reference%cv=3;reference%store_cv_results=.false.
  call model%fit(x,y(:,1),sample_weight=w);call reference%fit(rows,y(:,1),w)
  call require(model%alpha_==reference%alpha_,'CSC explicit folds')
  ! The final NaN occupies unused compressed capacity, not a matrix entry.
  duplicate=csc_from_arrays(3,2,[1,4,7],[3,1,1,3,2,1,1], &
    [3._dp,2._dp,-1._dp,1._dp,0._dp,1._dp,ieee_value(0._dp,ieee_quiet_nan)])
  model=ridge_cv();reference=ridge_cv();rows=csr_from_csc(duplicate)
  call model%fit(duplicate,[1._dp,2._dp,4._dp]);call reference%fit(rows,[1._dp,2._dp,4._dp])
  call require(model%alpha_==reference%alpha_,'CSC unsorted duplicates and unused capacity')
  v=model%predict(duplicate);r=reference%predict(rows)
  call require(all(v==r),'CSC query ignores unused capacity')
  call require(ieee_is_nan(duplicate%data(7)).and.all(duplicate%indices==[3,1,1,3,2,1,1]),'CSC caller storage retained')
  print *,'CSC RidgeCV fits, predictions, weighted scores, duplicates, capacity and refit lifecycle passed'
end program
