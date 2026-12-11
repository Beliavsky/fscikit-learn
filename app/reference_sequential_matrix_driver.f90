program reference_sequential_matrix_driver
  use sklearn,only:dp,sequential_feature_selector,ridge,linear_regression,decision_tree_regressor, &
    decision_tree_classifier,ridge_classifier,kneighbors_regressor,kneighbors_classifier,multi_task_elastic_net, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr,kfold
  use sklearn_matrix_regression,only:predict_matrix_regressor
  use sklearn_matrix_classification,only:classifier_matrix_response
  use sklearn_response_storage,only:matrix_prediction
  use sklearn_metrics,only:mean_squared_error,accuracy_score
  implicit none
  type(sequential_feature_selector)::model
  type(ridge)::reg
  type(linear_regression)::ols
  type(decision_tree_regressor)::rt
  type(decision_tree_classifier)::ct
  type(ridge_classifier)::rc
  type(kneighbors_regressor)::knr
  type(kneighbors_classifier)::knc
  type(multi_task_elastic_net)::mt
  type(kfold)::kf
  type(csr_matrix)::a,selected
  type(csc_matrix)::c,back
  class(*),allocatable::base
  real(dp),allocatable::x(:,:),y(:,:),z(:,:),inverse(:,:)
  integer::n,p,k,kind,storage,backward,mode,callback,plan,unit,out,i,calls
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=unit,file=trim(input),status='old')
  read(unit,*)n,p,k,kind,storage,backward,mode,callback,plan
  read(unit,'(a)')model%scoring
  allocate(x(n,p),y(n,k))
  do i=1,n;read(unit,*)y(i,:);enddo
  do i=1,n;read(unit,*)x(i,:);enddo
  close(unit)
  reg%alpha=.7_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
  rc%alpha=.7_dp;rc%solver='lsqr';rc%tol=1.e-12_dp
  rt%max_depth=3;rt%random_state=7;ct%max_depth=3;ct%random_state=7
  knr%n_neighbors=3;knc%n_neighbors=3
  mt%alpha=.03_dp;mt%l1_ratio=.4_dp;mt%tol=1.e-10_dp;mt%max_iter=2000
  select case(kind)
  case(0);allocate(base,source=reg)
  case(1);allocate(base,source=ols)
  case(2);allocate(base,source=rt)
  case(3);allocate(base,source=ct)
  case(4);allocate(base,source=rc)
  case(5);allocate(base,source=knr)
  case(6);allocate(base,source=knc)
  case(7);allocate(base,source=mt)
  end select
  model%cv=3;model%n_features_to_select=2
  if(backward/=0)model%direction='backward'
  select case(mode)
  case(1);model%n_features_to_select=0
  case(2);call model%set_n_features_to_select(.6_dp)
  case(3);model%n_features_to_select=0;model%use_tol=.true.;model%tol=.01_dp
  case(4);call model%set_n_features_to_select(1._dp)
  end select
  if(plan/=0)then
    kf%n_splits=3;model%cv_splits=kf%split(n)
    model%cv_splits=model%cv_splits([3,1,3,2])
  endif
  calls=0;if(callback/=0)model%matrix_score_function=>custom
  a=csr_from_dense(x);c=csc_from_csr(a)
  select case(storage)
  case(0);z=model%fit_transform(x,y,base)
  case(1);selected=model%fit_transform(a,y,base);z=selected%to_dense()
  case(2);selected=model%fit_transform(c,y,base);z=selected%to_dense()
  end select
  inverse=model%inverse_transform(z)
  open(newunit=out,file=trim(output),status='replace')
  write(out,*)model%n_features_to_select_,calls
  write(out,*)merge(1,0,model%get_support())
  do i=1,n;write(out,'(*(es26.17e3,1x))')z(i,:);enddo
  do i=1,n;write(out,'(*(es26.17e3,1x))')inverse(i,:);enddo
  close(out)
contains
  real(dp)function custom(estimator,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    type(matrix_prediction)::response
    calls=calls+1
    if(any(kind==[3,4,6]))then
      if(present(stored))then
        response=classifier_matrix_response(estimator,stored,'predict')
      else
        response=classifier_matrix_response(estimator,x,'predict')
      endif
      value=accuracy_score(nint(y),nint(response%values))
    else
      if(present(stored))then
        prediction=predict_matrix_regressor(estimator,stored)
      else
        prediction=predict_matrix_regressor(estimator,x)
      endif
      value=-mean_squared_error(y,prediction)
    endif
  end function
end program
