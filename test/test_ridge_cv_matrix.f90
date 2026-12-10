program test_ridge_cv_matrix
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_linear_model,only:ridge
  implicit none
  type(ridge_cv)::model
  type(ridge)::fold
  real(dp)::x(8,2),y(8,2),w(8),error
  real(dp),allocatable::p(:,:),saved(:,:,:)
  integer::i,j,k,t,train(7)
  do i=1,8
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))]
    y(i,:)=[2*x(i,1)+cos(real(i,dp)),10*x(i,2)+sin(2*real(i,dp))];w(i)=real(i,dp)/4
  enddo
  model%store_cv_results=.true.;model%alphas=[.1_dp,2._dp]
  call model%fit(x,y,w)
  call require(model%n_targets_==2.and.model%matrix_target_,'matrix target fitted state')
  call require(all(shape(model%cv_results_multi_)==[8,2,2]),'stored sample/target/alpha axes')
  do j=1,2
    fold%alpha=model%alphas(j)
    do i=1,8
      train=pack([(k,k=1,8)],[(k/=i,k=1,8)])
      call fold%fit(x(train,:),y(train,:),w(train));p=fold%predict_matrix(x(i:i,:))
      do t=1,2
        error=w(i)*(y(i,t)-p(1,t))**2
        call require(abs(error-model%cv_results_multi_(i,t,j))<1.e-9_dp*(1+error),'matrix storage matches direct LOO')
      enddo
    enddo
    call require(abs(model%cv_scores_(j)+sum(model%cv_results_multi_(:,:,j))/16)<1.e-12_dp, &
      'shared alpha aggregates all targets and observations')
  enddo
  saved=model%cv_results_multi_;model%store_cv_results=.false.;model%cv=2
  call model%fit(x,y,sample_weight=2._dp)
  call require(all(model%cv_results_multi_==saved),'disabled matrix storage retains earlier tensor')
  model%cv=0;model%store_cv_results=.true.
  call model%fit(x,y(:,1))
  call require(allocated(model%cv_results_).and..not.allocated(model%cv_results_multi_),'enabled vector fit replaces tensor')
  call model%fit(x,y(:,:1))
  call require(.not.model%matrix_target_.and.model%n_targets_==1,'LOO one-column source vector-prediction convention')
  print *,'RidgeCV matrix shared-alpha fitting, weighted LOO tensor and refit lifecycle native passed'
end program
