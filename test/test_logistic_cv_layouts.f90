program test_logistic_cv_layouts
  use sklearn_common,only:dp,require
  use sklearn_linear_model,only:logistic_regression_cv,logistic_regression
  implicit none
  type(logistic_regression_cv)::cv,binary
  type(logistic_regression)::base
  real(dp)::x(72,3)
  integer::y(72),target(72),labels(3),i,h
  labels=[-7,4,19]
  do i=1,72
    x(i,:)=[sin(.3_dp*i),cos(.7_dp*i),real(mod(i,4),dp)];y(i)=labels(mod(i,3)+1)
  end do
  cv%solver='lbfgs';cv%multi_class='ovr';cv%cs=[1._dp,.1_dp,.1_dp];cv%cv=3;cv%tol=1.e-10_dp
  call cv%fit(x,y)
  call require(all(shape(cv%score_paths_)==[3,3,3]).and.size(cv%n_iter_paths_,1)==3,'OvR CV class-indexed path layouts')
  call require(all(cv%n_iter_path_==maxval(cv%n_iter_paths_,dim=1)),'legacy CV iteration summary reduces heads')
  binary%solver='lbfgs';binary%cs=cv%cs;binary%tol=cv%tol;binary%splits=cv%cv_splits_
  do h=1,3
    target=merge(1,0,y==labels(h));call binary%fit(x,target)
    call require(maxval(abs(binary%score_paths_(1,:,:)-cv%score_paths_(h,:,:)))<1.e-14_dp,'OvR CV scores equal independent binary CV')
    call require(cv%c_(h)==binary%c_(1),'OvR independently selected regularization')
    call require(maxval(abs(cv%coef_(h,:)-binary%coef_(1,:)))<1.e-10_dp,'OvR refits equal independent binary CV')
    call require(all(cv%best_c_indices_by_class_(h,:)==binary%best_c_indices_),'OvR classwise selected indices')
  end do
  target=merge(1,0,y==labels(1));cv%multi_class='multinomial';cv%cs=[.7_dp];call cv%fit(x,target)
  call require(size(cv%coefs_paths_,1)==1.and.size(cv%n_iter_paths_,1)==1,'binary multinomial compressed public and complete solver layout')
  base%solver='lbfgs';base%multi_class='multinomial';base%c=.7_dp;base%tol=cv%tol;call base%fit(x,target)
  call require(maxval(abs(cv%coef_-base%coef_))<1.e-7_dp,'binary multinomial CV refit reaches direct model')
  cv%refit=.false.;cv%multi_class='ovr';cv%cs=[1._dp,.1_dp];call cv%fit(x,y)
  call require(size(cv%n_iter_per_class_)==0.and.size(cv%optimization_messages_)==0,'CV coefficient averaging clears refit-only statuses')
  do h=1,3
    call require(abs(cv%c_(h)-sum(cv%cs_(cv%best_c_indices_by_class_(h,:)))/3)<1.e-14_dp,'OvR no-refit averages selected C per class')
  end do
  cv%solver='native-newton';cv%multi_class='auto';cv%refit=.true.;call cv%fit(x,target)
  call require(size(cv%n_iter_paths_,1)==1.and.size(cv%score_paths_,1)==1,'legacy refit replaces prior OvR path layouts')
  print *,'LogisticRegressionCV classwise selection, binary multinomial paths and refit lifecycle: PASS'
end program
