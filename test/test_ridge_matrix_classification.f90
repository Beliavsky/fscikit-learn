program test_ridge_matrix_classification
 use sklearn,only:dp,ridge_classifier,ridge_classifier_cv,ridge,accuracy_score
 use sklearn_common,only:require
 implicit none
 type(ridge_classifier)::model,refit
 type(ridge_classifier_cv)::cv
 type(ridge)::regressor
 real(dp)::x(18,3),w(18),target(18,3),error
 real(dp),allocatable::decision(:,:),expected(:,:),stored(:,:,:)
 integer::y(18,3),keep(17),i,j,k,a
 do i=1,18
  x(i,:)=[real(i,dp)/10,sin(real(i,dp)),cos(real(i,dp))]
  y(i,:)=[mod(i,2),mod(i/2,2),0];w(i)=real(mod(i,3)+1,dp)
 end do
 w(1)=0;target=real(2*y-1,dp);model%alpha=.3_dp;regressor%alpha=.3_dp
 call model%fit(x,y,w);call regressor%fit(x,target,w)
 call require(model%multilabel_.and.model%n_outputs_==3,'RidgeClassifier records multilabel target state')
 call require(all(model%classes_==[0,1,2]),'RidgeClassifier classes are output positions for multilabel indicators')
 call require(maxval(abs(model%coef_-regressor%coef_matrix_))<1.e-11_dp,'joint ridge classifier matches signed-target solve')
 decision=model%decision_function(x);expected=regressor%predict_matrix(x)
 call require(maxval(abs(decision-expected))<1.e-11_dp,'multilabel classifier margins')
 call require(all(model%predict_matrix(x)==merge(1,0,decision>0)),'multilabel decisions use a strict zero threshold')
 call require(abs(model%score(x,y,w)-accuracy_score(y,model%predict_matrix(x),sample_weight=w))<1.e-14_dp, &
  'weighted RidgeClassifier subset accuracy')
 cv%alphas=[.01_dp,.1_dp,1._dp];cv%store_cv_results=.true.;call cv%fit(x,y,w)
 do a=1,3
  refit%alpha=cv%alphas(a)
  do i=1,18
   k=0
   do j=1,18
    if(j==i)cycle
    k=k+1;keep(k)=j
   end do
   call refit%fit(x(keep,:),y(keep,:),w(keep));decision=refit%decision_function(x(i:i,:))
   do j=1,3
    error=w(i)*(target(i,j)-decision(1,j))**2
    call require(abs(error-cv%cv_results_(i,j,a))<1.e-9_dp,'multilabel analytic LOO agrees with independent refits')
   end do
  end do
 end do
 refit%alpha=cv%alpha_;call refit%fit(x,y,w)
 call require(maxval(abs(refit%coef_-cv%coef_))<1.e-12_dp,'RidgeClassifierCV refits selected matrix-target alpha')
 call model%fit(x,y(:,1))
 call require(.not.model%multilabel_.and.model%n_outputs_==1,'vector refit clears multilabel state')
 call model%fit(x,spread(7,1,18));call require(all(model%predict(x)==7),'single-class RidgeClassifier target')
 stored=cv%cv_results_
 cv%store_cv_results=.false.;call cv%fit(x,y)
 call require(allocated(cv%cv_results_).and.all(cv%cv_results_==stored),'disabled matrix storage retains previous CV history')
 print *,'multilabel ridge classification tests passed'
end program
