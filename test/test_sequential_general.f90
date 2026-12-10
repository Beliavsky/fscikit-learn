program test_sequential_general
  use sklearn,only:dp,sequential_feature_selector,logistic_regression,gaussian_nb,kneighbors_classifier, &
    kneighbors_regressor,dummy_regressor,linear_regression,ridge
  use sklearn_common,only:require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_feature_extraction,only:feature_string
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(sequential_feature_selector)::model,copy
  type(logistic_regression)::lr
  type(gaussian_nb)::nb
  type(kneighbors_classifier)::knn
  type(kneighbors_regressor)::knr
  type(dummy_regressor)::dummy
  type(linear_regression)::ols
  type(ridge)::regularized
  type(csr_matrix)::a,zs
  type(csc_matrix)::c,restored
  type(feature_string),allocatable::names(:)
  real(dp)::x(48,5),y(48),one(8,3),tiny(8)
  real(dp),allocatable::z(:,:),v(:,:),original(:,:)
  logical,allocatable::mask(:)
  integer::i,labels(48)
  character(32)::mode
  do i=1,48
    x(i,:)=[sin(real(mod(i-1,24),dp)),merge(-1._dp,1._dp,i<=24),cos(real(mod(i-1,24)*2,dp)), &
      sin(real(mod(i-1,24)*3,dp)),cos(real(mod(i-1,24)*5,dp))]
  enddo
  labels=merge(4,9,x(:,2)<0);y=real(labels,dp);a=csr_from_dense(x);c=csc_from_csr(a)
  lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  model%n_features_to_select=1
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('unfitted');z=model%transform(x);error stop 'unfitted selection accepted'
  case('fraction_zero');call model%set_n_features_to_select(0._dp);error stop 'zero fraction accepted'
  case('fraction_large');call model%set_n_features_to_select(1.1_dp);error stop 'large fraction accepted'
  case('fraction_nan');call model%set_n_features_to_select(ieee_value(0._dp,ieee_quiet_nan));error stop 'NaN fraction accepted'
  case('plan_empty','plan_index','plan_unallocated','plan_empty_train')
    if(mode=='plan_empty')then
      allocate(model%cv_splits(0))
    else
      allocate(model%cv_splits(1))
      if(mode=='plan_index')then
        model%cv_splits(1)%train=[0,1];model%cv_splits(1)%test=[2]
      else if(mode=='plan_empty_train')then
        allocate(model%cv_splits(1)%train(0));model%cv_splits(1)%test=[2]
      endif
    endif
    call model%fit(x,y,ols);error stop 'invalid CV plan accepted'
  case('unknown_scorer')
    model%scoring='not_a_scorer';call model%fit(x,y,ols);error stop 'unknown scorer accepted'
  case('sparse_dense_base')
    call model%fit(a,labels,nb);error stop 'dense base sparse fit accepted'
  end select
  call model%fit(x,labels,lr)
  call require(all(model%get_support_indices()==[2]),'default stratified classification selects informative feature')
  call require(.not.allocated(lr%coef_),'classifier input remains unfitted')
  model%scoring='roc_auc';call model%fit(a,labels,lr)
  call require(all(model%get_support_indices()==[2]),'sparse logistic response scorer')
  model%scoring='neg_log_loss';zs=model%fit_transform(c,labels,lr)
  call require(zs%n_cols==1.and.all(zs%to_dense()==x(:,[2])),'CSC fit-transform returns selected CSR')
  restored=model%inverse_transform(zs);original=restored%to_dense()
  call require(all(original(:,2)==x(:,2)).and.count(original/=0)==48,'sparse inverse inserts zero columns')
  names=model%get_feature_names_out();call require(names(1)%text=='x1','generated selected names')
  names=model%get_feature_names_out([character(8)::'first','signal','third','fourth','last'])
  call require(names(1)%text=='signal','explicit selected names')
  model%scoring='accuracy';call model%fit(a,labels,knn)
  call require(all(model%get_support_indices()==[2]),'sparse neighbor classifier base')
  call model%fit(x,labels,nb)
  call require(all(model%get_support_indices()==[2]),'dense Gaussian classifier base')
  model%scoring='neg_mean_absolute_error';call model%fit(a,y,knr)
  call require(all(model%get_support_indices()==[2]),'sparse neighbor regression base')
  regularized%solver='lsqr';regularized%alpha=.7_dp;regularized%tol=1.e-10_dp;regularized%max_iter=1000
  model%scoring='neg_mean_squared_error';call model%fit(a,y,regularized)
  call require(all(model%get_support_indices()==[2]),'sparse Ridge uses a supported iterative solver')
  call model%set_n_features_to_select(.5_dp);model%scoring='auto';call model%fit(x,y,ols)
  call require(model%n_features_to_select_==2,'fractional feature selection floors feature count')
  call model%set_n_features_to_select(1._dp);call model%fit(a,y,ols)
  call require(model%n_features_to_select_==5,'fraction one includes all columns')
  model%direction='backward';model%cv=100
  call model%fit(a,labels(:2),nb)
  call require(all(model%support_),'zero-removal sparse dense-only base skips fitting and fold materialization')
  model%direction='forward';model%cv=5
  call model%set_n_features_to_select(.01_dp);zs=model%fit_transform(c,y,ols)
  call require(zs%n_cols==0.and.zs%nnz()==0.and.zs%n_rows==48,'fraction can select no columns')
  call model%set_n_features_to_select(2);model%score_function=>same_score
  call model%fit(a,y,dummy)
  call require(all(model%get_support_indices()==[1,2]),'callback equal scores preserve input order')
  copy=model;model%direction='backward';call model%fit(x,y,dummy)
  call require(all(model%get_support_indices()==[4,5]),'backward callback selection')
  call require(all(copy%get_support_indices()==[1,2]),'selector state deep copy')
  nullify(model%score_function);model%direction='forward';model%scoring='neg_mean_squared_error'
  allocate(model%cv_splits(2))
  model%cv_splits(1)%train=[(i,i=1,24)];model%cv_splits(1)%test=[(i,i=25,48)]
  model%cv_splits(2)%train=[(i,i=25,48)];model%cv_splits(2)%test=[(i,i=1,24)]
  call model%fit(a,y,ols)
  call require(model%n_features_to_select_==2,'explicit regression fold plan')
  deallocate(model%cv_splits);model%scoring='auto';model%cv=8
  do i=1,8
    one(i,:)=[real(i,dp),real(i*i,dp),real(mod(i,3),dp)];tiny(i)=real(i,dp)
  enddo
  call model%fit(one,tiny,dummy)
  call require(all(model%get_support_indices()==[1,2]),'one-row R2 folds retain NaN score ordering')
  model%cv=2;call model%set_n_features_to_select(1)
  call model%fit(one(:2,:2),tiny(:2),ols)
  call require(all(model%get_support_indices()==[1]),'two-sample OLS selection accepts one-row test folds')
  print *,'general SequentialFeatureSelector: PASS'
contains
  real(dp)function same_score(model,x,stored,yr,yi)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:),yr(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    value=0
  end function
end program
