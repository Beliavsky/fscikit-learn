program test_ridge_cv_weights
  use sklearn_common,only:dp,require
  use sklearn_model_selection,only:ridge_cv
  use sklearn_base_dispatch,only:train_regressor,base_weighted
  implicit none
  type(ridge_cv)::model,scalar,vector
  real(dp)::x(12,2),y(12),w(12)
  real(dp),allocatable::p(:),matrix(:,:)
  integer::i
  call require(model%cv==0,'RidgeCV defaults to source leave-one-out selection')
  do i=1,12
    x(i,:)=[real(i,dp)/3,sin(real(i,dp))];y(i)=2*x(i,1)-x(i,2)+cos(real(i,dp))
  enddo
  w=1;w(1)=4;w(3)=0
  call model%fit(x,y,sample_weight=w)
  call require(model%alpha_>0.and.allocated(model%cv_scores_),'public weighted LOO selection')
  call require(model%n_features_in_==2.and.model%n_targets_==1,'LOO fitted feature/target metadata')
  p=model%predict(x);matrix=model%predict_matrix(x)
  call require(maxval(abs(p-matrix(:,1)))<3.e-14_dp*(1+maxval(abs(p))), &
    'LOO vector and matrix prediction state agree')
  call scalar%fit(x,y,sample_weight=2._dp);w=2
  call vector%fit(x,y,sample_weight=w)
  call require(scalar%alpha_==vector%alpha_,'scalar LOO weight selects same candidate')
  call require(maxval(abs(scalar%coef_-vector%coef_))==0,'scalar and vector LOO weights agree')
  model%cv=3
  call require(base_weighted(model),'weighted explicit-fold RidgeCV is available in compositions')
  call train_regressor(model,x,y,w)
  call require(model%alpha_>0.and.size(model%cv_scores_)==3,'weighted fold selection through common dispatch')
  call require(model%n_features_in_==2,'explicit-fold fitted feature metadata')
  model%cv=0
  call model%fit(x(:,:1),y)
  call require(size(model%coef_)==1.and.size(model%coef_matrix_,2)==1,'LOO refit clears wider fitted state')
  print *,'RidgeCV default, public weights, scalar weights, composition and refit native passed'
end program
