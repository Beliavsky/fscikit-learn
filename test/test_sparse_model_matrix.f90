program test_sparse_model_matrix
 use sklearn_common,only:dp,require
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:linear_regression,ridge,ransac_regressor,sgd_regressor,logistic_regression
 use sklearn_neural_network,only:mlp_regressor,mlp_classifier
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use,intrinsic::ieee_exceptions
 implicit none
 type(select_from_model)::m,prefit
 type(linear_regression)::base,reference
 type(ridge)::regularized
 type(ransac_regressor)::robust
 type(mlp_regressor)::mlpr
 type(mlp_classifier)::mlpc
 type(sgd_regressor)::stochastic
 type(logistic_regression)::logit
 type(csr_matrix)::x,z,big
 type(csc_matrix)::columns,back
 real(dp)::a(24,4),y(24,2),w(24)
 real(dp),allocatable::scores(:),large_y(:,:),expected(:,:)
 logical::f0(size(ieee_all)),f1(size(ieee_all))
 type(ieee_status_type)::status
 integer::i
 do i=1,24
  a(i,:)=[sin(real(i,dp)),cos(real(i*2,dp)),sin(real(i*3,dp)),cos(real(i,dp))]
 end do
 y(:,1)=3*a(:,1);y(:,2)=-2*a(:,3);w=1;w(:2)=0
 x=csr_from_dense(a);columns=csc_from_csr(x)
 call reference%fit(x,y,w)
 z=m%fit_transform(x,y,base,sample_weight=w);scores=m%feature_importances()
 call require(maxval(abs(scores-sum(abs(reference%coef_matrix_),dim=1)))<1.e-12_dp,'all response coefficients used for sparse importances')
 call require(all(m%get_support().eqv.[.true.,.false.,.true.,.false.]),'joint OLS selected informative columns')
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.);call ieee_get_flag(ieee_all,f0)
 z=m%fit_transform(columns,y,reference,sample_weight=w);back=m%inverse_transform(z)
 call ieee_get_flag(ieee_all,f1);call require(all(f0.eqv.f1),'matrix sparse lifecycle preserves IEEE flags');call ieee_set_status(status)
 prefit%prefit=.true.;z=prefit%fit_transform(columns,reference)
 call require(z%n_cols==2,'prefit matrix coefficient model recognized without scalar coef')
 call m%fit(a,y,base,sample_weight=w);scores=m%feature_importances()
 call require(maxval(abs(scores-[3._dp,0._dp,2._dp,0._dp]))<1.e-12_dp,'dense OLS matrix integration')
 regularized%solver='lsqr';regularized%alpha_per_target=[.5_dp,2._dp]
 z=m%fit_transform(columns,y,regularized,sample_weight=w)
 call require(z%n_cols>0,'per-target ridge sparse matrix fit')
 call m%fit(a,y,regularized,sample_weight=w)
 robust%random_state=17;robust%max_trials=5;z=m%fit_transform(x,y,robust)
 call require(z%n_cols==2,'native RANSAC fitted-base coefficient matrix adapter')
 ! Integer matrix regression and one-column vector backends.
 z=m%fit_transform(columns,int(y*10),base)
 stochastic%max_iter=2;stochastic%tol=-1;z=m%fit_transform(x,y(:,:1),stochastic)
 logit%solver='lbfgs';z=m%fit_transform(columns,reshape(mod([(i,i=1,24)],2),[24,1]),logit)
 ! Existing multilabel/joint MLP methods with an explicit first-layer importance getter.
 mlpr%hidden_layer_sizes=[3];mlpr%max_iter=2;mlpr%shuffle=.false.;mlpr%warm_start=.true.
 mlpc%hidden_layer_sizes=[3];mlpc%max_iter=2;mlpc%shuffle=.false.;mlpc%warm_start=.true.
 m%importance_getter='callback';m%importance_func=>mlp_importance
 call mlpr%fit(x,y);z=m%fit_transform(columns,y,mlpr)
 expected=transpose(mlpr%layers_(1)%weights)
 select type(fitted=>m%estimator_)
 type is(mlp_regressor);call require(all(transpose(fitted%layers_(1)%weights)==expected),'joint MLP cold clone of fitted prototype')
 end select
 z=m%fit_transform(x,reshape(mod([(i,i=1,48)],2),[24,2]),mlpc)
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 allocate(large_y(100000,2));large_y=0;large_y(100000,:)=[2._dp,4._dp]
 m=select_from_model();base%fit_intercept=.false.;z=m%fit_transform(big,large_y,base)
 call require(z%n_cols==1.and.z%nnz()==1,'100000-square joint sparse fit never densifies')
 print *,'Sparse model matrix: joint regression, multilabel MLP, prefit, dense, IEEE and large lifecycle: PASS'
contains
 subroutine mlp_importance(model,values,matrix)
  class(*),intent(in)::model
  real(dp),allocatable,intent(out)::values(:,:)
  logical,intent(out)::matrix
  matrix=.true.
  select type(model)
  type is(mlp_regressor);values=transpose(model%layers_(1)%weights)
  type is(mlp_classifier);values=transpose(model%layers_(1)%weights)
  end select
 end subroutine
end program
