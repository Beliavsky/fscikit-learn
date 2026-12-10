program test_ridge_cv_results
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_linear_model,only:ridge
  implicit none
  type(ridge_cv)::model
  type(ridge)::fold
  real(dp)::x(6,2),y(6),w(6),error
  real(dp),allocatable::pred(:),saved(:,:)
  integer::i,j,k,train(5)
  call require(.not.model%store_cv_results.and..not.allocated(model%cv_results_),'stored results opt in')
  do i=1,6
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))];y(i)=2*x(i,1)-x(i,2)+cos(real(i,dp));w(i)=real(i,dp)/4
  enddo
  model%store_cv_results=.true.;model%alphas=[.1_dp,2._dp]
  call model%fit(x,y,w)
  call require(all(shape(model%cv_results_)==[6,2]),'stored results sample/alpha axes')
  do j=1,2
    fold%alpha=model%alphas(j)
    do i=1,6
      train=pack([(k,k=1,6)],[(k/=i,k=1,6)])
      call fold%fit(x(train,:),y(train),w(train))
      pred=fold%predict(x(i:i,:));error=w(i)*(y(i)-pred(1))**2
      call require(abs(error-model%cv_results_(i,j))<1.e-10_dp*(1+error),'stored errors match direct weighted LOO fits')
    enddo
    call require(abs(model%cv_scores_(j)+sum(model%cv_results_(:,j))/6)<1.e-13_dp,'stored error mean matches score')
  enddo
  saved=model%cv_results_;model%store_cv_results=.false.
  call model%fit(x(:4,:),y(:4))
  call require(all(shape(model%cv_results_)==[6,2]).and.all(model%cv_results_==saved),'source retains results when disabled')
  model%cv=2;call model%fit(x,y)
  call require(all(model%cv_results_==saved),'explicit CV with storage disabled retains earlier results')
  model%cv=0;model%store_cv_results=.true.;model%alphas=[1._dp]
  call model%fit(x(:4,:),y(:4),sample_weight=2._dp)
  call require(all(shape(model%cv_results_)==[4,1]),'enabled refit replaces stored shape')
  print *,'RidgeCV stored results, direct weighted LOO and source refit lifecycle native passed'
end program
