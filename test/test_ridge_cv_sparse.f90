program test_ridge_cv_sparse
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_exceptions
  implicit none
  type(ridge_cv)::dense,sparse,independent
  type(csr_matrix)::x,duplicates,large
  real(dp)::a(18,3),y(18,2),w(18)
  real(dp),allocatable::prediction(:,:),expected(:,:),v(:),z(:)
  type(ieee_status_type)::saved_status
  logical::flags_before(size(ieee_all)),flags_after(size(ieee_all)),halts_before(size(ieee_all)),halts_after(size(ieee_all))
  integer::i,k
  do i=1,18
    a(i,:)=[real(mod(i,3),dp),sin(real(i,dp)),0._dp]
    if(mod(i,2)==0)a(i,2)=0
    y(i,:)=[2*a(i,1)-a(i,2),cos(2*real(i,dp))];w(i)=.5_dp+real(i,dp)/18
  enddo
  x=csr_from_dense(a);sparse%store_cv_results=.true.;dense%store_cv_results=.true.
  call sparse%fit(x,y,w);call dense%fit(a,y,w)
  call require(sparse%alpha_==dense%alpha_,'sparse shared alpha')
  prediction=sparse%predict_matrix(x);expected=dense%predict_matrix(a)
  call require(maxval(abs(prediction-expected))<1.e-9_dp,'sparse matrix prediction')
  call require(maxval(abs(sparse%cv_results_multi_-dense%cv_results_multi_))<1.e-9_dp,'sparse stored weighted LOO errors')
  sparse%select_alpha_per_target=.true.;call sparse%fit(x,y,w)
  do k=1,2
    call independent%fit(x,y(:,k),w)
    call require(independent%alpha_==sparse%alphas_selected_(k),'independent sparse target alpha')
  enddo
  sparse%select_alpha_per_target=.false.;sparse%store_cv_results=.false.;sparse%cv=3
  dense%store_cv_results=.false.;dense%cv=3
  call sparse%fit(x,y(:,1),w);call dense%fit(a,y(:,1),w)
  call require(sparse%alpha_==dense%alpha_,'sparse explicit folds select alpha')
  ! Duplicate, unsorted entries and explicit zeros represent the same design.
  duplicates=csr_from_arrays(3,2,[1,4,6,8],[2,1,2,2,1,1,2],[2._dp,1._dp,-1._dp,0._dp,2._dp,3._dp,1._dp])
  sparse=ridge_cv();dense=ridge_cv()
  call sparse%fit(duplicates,[1._dp,2._dp,4._dp]);call dense%fit(duplicates%to_dense(),[1._dp,2._dp,4._dp])
  call require(sparse%alpha_==dense%alpha_,'duplicate sparse entries')
  call require(all(duplicates%indices==[2,1,2,2,1,1,2]),'CSR input is not canonicalized in place')
  ! A wide sparse fit must use row Gram storage, rather than a p-by-p matrix.
  large%n_rows=4;large%n_cols=100000
  large%indptr=[1,2,3,4,5];large%indices=[1,100000,1,100000];large%data=[1._dp,2._dp,3._dp,4._dp]
  call ieee_get_status(saved_status)
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags_before);call ieee_get_halting_mode(ieee_all,halts_before)
  call sparse%fit(large,[1._dp,2._dp,3._dp,4._dp],2._dp)
  call ieee_get_flag(ieee_all,flags_after);call ieee_get_halting_mode(ieee_all,halts_after)
  call require(all(flags_before.eqv.flags_after).and.all(halts_before.eqv.halts_after),'sparse GCV preserves IEEE state')
  call ieee_set_status(saved_status)
  v=sparse%predict(large)
  call require(size(sparse%coef_)==100000.and.size(v)==4,'wide sparse GCV dimensions')
  call require(count(sparse%coef_/=0._dp)<=2,'wide fit retains zero coefficients for empty columns')
  print *,'Sparse RidgeCV vector/matrix, weights, LOO, explicit CV, duplicates and wide storage passed'
end program
