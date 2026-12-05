program test_sparse_model_fit
 use sklearn_common,only:dp,require
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:linear_regression,ridge,logistic_regression,logistic_regression_cv, &
  sgd_regressor,sgd_classifier,perceptron,passive_aggressive_classifier,passive_aggressive_regressor, &
  huber_regressor,ransac_regressor,tweedie_regressor,poisson_regressor,gamma_regressor
 use sklearn_neural_network,only:mlp_classifier,mlp_regressor
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc
 use,intrinsic::ieee_exceptions
 implicit none
 type(csr_matrix)::x,z,big
 type(csc_matrix)::columns
 type(select_from_model)::m
 type(linear_regression)::ols
 type(ridge)::regularized
 type(logistic_regression)::logit
 type(logistic_regression_cv)::cv
 type(sgd_regressor)::sgdr
 type(sgd_classifier)::sgdc
 type(perceptron)::perc
 type(passive_aggressive_regressor)::par
 type(passive_aggressive_classifier)::pac
 type(huber_regressor)::huber
 type(ransac_regressor)::ransac
 type(tweedie_regressor)::glm
 type(poisson_regressor)::poisson
 type(gamma_regressor)::gamma
 type(mlp_classifier)::mlpc
 type(mlp_regressor)::mlpr
 type(multinomial_nb)::nb
 type(bernoulli_nb)::bnb
 type(complement_nb)::cnb
 real(dp)::dense(18,4),y(18),w(18)
 real(dp),allocatable::large_y(:)
 integer::labels(18),i
 do i=1,18
  dense(i,:)=[real(mod(i,5),dp),real(mod(i*3,7),dp),real(mod(i*2,3),dp),real(mod(i,2),dp)]
 end do
 y=3+dense(:,1)*.7_dp+dense(:,2)*.2_dp;labels=mod([(i,i=1,18)],2);w=1;w(:2)=0
 x=csr_from_dense(dense);columns=csc_from_csr(x)
 regularized%solver='lsqr';regularized%tol=1.e-10_dp
 logit%solver='lbfgs';logit%warm_start=.true.;logit%max_iter=100
 cv%solver='lbfgs';cv%cv=2;cv%cs=[.1_dp,1._dp];cv%max_iter=100
 sgdr%max_iter=3;sgdr%tol=-1;sgdr%warm_start=.true.
 sgdc%max_iter=3;sgdc%tol=-1;sgdc%warm_start=.true.
 perc%max_iter=3;perc%tol=-1;perc%shuffle=.false.;perc%warm_start=.true.
 par%max_iter=3;par%tol=-1;par%shuffle=.false.;par%warm_start=.true.
 pac%max_iter=3;pac%tol=-1;pac%shuffle=.false.;pac%warm_start=.true.
 huber%warm_start=.true.;huber%max_iter=100
 ransac%max_trials=4;ransac%random_state=42
 glm%warm_start=.true.;poisson%warm_start=.true.;gamma%warm_start=.true.
 mlpc%hidden_layer_sizes=[3];mlpc%max_iter=3;mlpc%warm_start=.true.;mlpc%shuffle=.false.
 mlpr%hidden_layer_sizes=[3];mlpr%max_iter=3;mlpr%warm_start=.true.;mlpr%shuffle=.false.
 call exercise(ols,.false.,.true.);call exercise(regularized,.false.,.true.)
 call exercise(logit,.true.,.true.);call exercise(cv,.true.,.true.)
 call exercise(sgdr,.false.,.true.);call exercise(sgdc,.true.,.true.)
 call exercise(perc,.true.,.true.);call exercise(par,.false.,.false.);call exercise(pac,.true.,.false.)
 call exercise(huber,.false.,.true.);call exercise(ransac,.false.,.true.)
 call exercise(glm,.false.,.true.);call exercise(poisson,.false.,.true.);call exercise(gamma,.false.,.true.)
 call exercise(mlpc,.true.,.false.);call exercise(mlpr,.false.,.false.)
 call exercise(nb,.true.,.true.);call exercise(bnb,.true.,.true.);call exercise(cnb,.true.,.true.)
 ! Integer regression targets and real-valued classifier labels use the same dispatch.
 call m%fit(x,labels,ols);call m%fit(columns,real(labels,dp),logit)
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 allocate(large_y(100000));large_y=0;large_y(100000)=1
 sgdr%max_iter=1;sgdr%warm_start=.false.;m=select_from_model();z=m%fit_transform(big,large_y,sgdr)
 call require(z%n_cols==1.and.z%nnz()==1,'large sparse model fitting does not densify')
 print *,'Sparse model fit: 19 bases, weighted fits, cold clones, CSR/CSC, IEEE and large lifecycle: PASS'
contains
 subroutine importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(model)
  class is(linear_regression);values=reshape(model%coef_,[1,size(model%coef_)])
  class is(logistic_regression);values=model%coef_
  type is(sgd_regressor);values=reshape(model%coef_,[1,size(model%coef_)])
  type is(sgd_classifier);values=model%coef_
  type is(perceptron);values=model%coef_
  type is(passive_aggressive_classifier);values=model%coef_
  class is(multinomial_nb);values=model%feature_log_prob_
  type is(mlp_classifier);values=transpose(model%layers_(1)%weights)
  type is(mlp_regressor);values=transpose(model%layers_(1)%weights)
  class default;call require(.false.,'unexpected fitted base')
  end select
 end subroutine
 subroutine exercise(base,classifier,weighted)
  class(*),intent(in)::base
  logical,intent(in)::classifier,weighted
  class(*),allocatable::direct
  type(select_from_model)::selector
  type(csr_matrix)::selected
  real(dp),allocatable::expected(:,:),actual(:,:)
  logical::matrix,f0(size(ieee_all)),f1(size(ieee_all))
  type(ieee_status_type)::status
  allocate(direct,source=base)
  call fit_direct(direct,classifier,weighted);call importance(direct,expected,matrix)
  selector%importance_getter='callback';selector%importance_func=>importance
  call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
  if(classifier)then
   if(weighted)then;selected=selector%fit_transform(columns,labels,direct,w)
   else;selected=selector%fit_transform(columns,labels,direct);end if
  else
   if(weighted)then;selected=selector%fit_transform(x,y,direct,w)
   else;selected=selector%fit_transform(x,y,direct);end if
  end if
  call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'sparse fitting preserves IEEE flags');call ieee_set_status(status)
  call importance(selector%estimator_,actual,matrix)
  call require(all(actual==expected),'sparse wrapper uses cold constructor-only clone of fitted prototype')
  call require(selector%n_features_in_==4,'sparse fit feature metadata')
  call importance(direct,actual,matrix);call require(all(actual==expected),'fitted prototype remains unchanged')
 end subroutine
 subroutine fit_direct(model,classifier,weighted)
  class(*),intent(inout)::model
  logical,intent(in)::classifier,weighted
  select type(model)
  type is(linear_regression);call model%fit(x,y,w)
  type is(ridge);call model%fit(x,y,w)
  type is(huber_regressor);call model%fit(x,y,w)
  type is(ransac_regressor);call model%fit(x,y,w)
  class is(tweedie_regressor);call model%fit(x,y,w)
  class is(logistic_regression);call model%fit(x,labels,w)
  type is(sgd_regressor);call model%fit(x,y,w)
  type is(sgd_classifier);call model%fit(x,labels,w)
  type is(perceptron);call model%fit(x,labels,w)
  type is(passive_aggressive_regressor);call model%fit(x,y)
  type is(passive_aggressive_classifier);call model%fit(x,labels)
  type is(mlp_regressor);call model%fit(x,y)
  type is(mlp_classifier);call model%fit(x,labels)
  class is(multinomial_nb);call model%fit(x,labels,w)
  class default;call require(.false.,'unknown direct base')
  end select
 end subroutine
end program
