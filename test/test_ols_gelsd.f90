program test_ols_gelsd
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:linear_regression
 use sklearn_ols_lstsq,only:ols_lstsq
 use,intrinsic::ieee_exceptions
 implicit none
 type(linear_regression)::model
 real(dp)::x(3,7),y(3,2),saved(3,7),target(3,2)
 real(dp),allocatable::coef(:,:),singular(:),prediction(:,:)
 integer::rank,i
 logical::before(size(ieee_all)),after(size(ieee_all)),flags(size(ieee_all)),post(size(ieee_all))
 x=0
 do i=1,3
  x(i,i)=1
 enddo
 y(:,1)=[1._dp,2._dp,3._dp];y(:,2)=[-.5_dp,2._dp,4._dp]
 saved=x;target=y
 call ieee_get_halting_mode(ieee_all,before);call ieee_get_flag(ieee_all,flags)
 call ols_lstsq(x,y,coef,singular,rank)
 call ieee_get_halting_mode(ieee_all,after);call ieee_get_flag(ieee_all,post)
 call require(all(before.eqv.after).and.all(flags.eqv.post),'GELSD preserves caller IEEE state')
 call require(rank==3.and.all(singular==1),'wide GELSD rank and singular values')
 call require(all(coef(:,1:3)==transpose(y)).and.all(coef(:,4:)==0),'wide GELSD minimum norm coefficients')
 call require(all(x==saved).and.all(y==target),'GELSD preserves input panels')
 model%fit_intercept=.false.;call model%fit(x,y);prediction=model%predict_matrix(x)
 call require(all(prediction==y).and.model%rank_==3,'wide multi-target estimator uses GELSD')
 x=0;call model%fit(x,y)
 call require(model%rank_==0.and.all(model%singular_==0).and.all(model%coef_matrix_==0),'zero design has valid bounds and zero solution')
 print *,'DGELSD OLS storage, minimum norm and IEEE state: PASS'
end program
