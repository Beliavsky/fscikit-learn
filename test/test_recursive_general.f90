program test_recursive_general
  use sklearn,only:dp,rfe,rfecv,decision_tree_classifier,decision_tree_regressor, &
    random_forest_regressor,random_forest_classifier,sgd_classifier,ridge_classifier,ridge,gaussian_nb, &
    svc,svr,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_common,only:require
  implicit none
  type(rfe)::model,copy
  type(rfecv)::cv
  type(decision_tree_regressor)::tree
  type(decision_tree_classifier)::classifier
  type(random_forest_regressor)::forest
  type(random_forest_classifier)::votes
  type(sgd_classifier)::sgd
  type(ridge_classifier)::rc
  type(ridge)::reg
  type(gaussian_nb)::nb
  type(svc)::kernel_classifier
  type(svr)::kernel_regressor
  type(csr_matrix)::a,z
  type(csc_matrix)::c
  real(dp)::x(80,5),y(80),real_labels(80)
  real(dp),allocatable::prediction(:),saved(:,:),prob(:,:),margin(:,:),importance(:)
  integer::i,j,yi(80)
  character(32)::mode
  do i=1,80
    do j=1,5
      x(i,j)=sin(i*j*.73_dp)+cos(i*(j+1)*.17_dp)
    enddo
  enddo
  y=3*x(:,2);yi=merge(9,-4,y>0);real_labels=real(yi,dp)
  a=csr_from_dense(x);c=csc_from_csr(a)
  model%n_features_to_select=1
  tree%random_state=7;tree%max_depth=5;classifier%random_state=7;classifier%max_depth=3
  forest%n_estimators=7;forest%random_state=7;forest%bootstrap=.false.;call forest%set_max_features(1._dp)
  votes%n_estimators=7;votes%random_state=7;votes%bootstrap=.false.;call votes%set_max_features(1._dp)
  reg%solver='lsqr';reg%alpha=.7_dp;reg%tol=1.e-10_dp
  call get_command_argument(1,mode)
  select case(trim(mode))
  case('missing_importance');call model%fit(x,yi,nb);error stop 'NB auto importance accepted'
  case('wrong_getter');model%importance_getter='coef_';call model%fit(x,y,tree);error stop 'tree coef getter accepted'
  case('missing_callback');model%importance_getter='callback';call model%fit(x,y,reg);error stop 'null callback accepted'
  case('bad_callback');model%importance_getter='callback';model%importance_function=>wrong_size;call model%fit(x,y,reg);error stop 'wrong size accepted'
  case('real_class');real_labels(1)=.25_dp;call model%fit(x,real_labels,classifier);error stop 'fractional class accepted'
  case('no_proba');call model%fit(x,yi,rc);prob=model%predict_proba(x);error stop 'ridge proba accepted'
  end select
  call model%fit(a,y,tree)
  call require(all(model%get_support_indices()==[2]),'sparse CART regression selection')
  call require(model%score(c,y)>.99_dp,'CART selected response')
  call require(.not.allocated(tree%nodes_),'tree prototype remains unfitted')
  copy=model;call model%fit(c,real_labels,classifier)
  call require(all(model%get_support_indices()==[2]).and.model%score(a,yi)==1,'real-label classifier tags')
  call require(model%score(a,real_labels)==1.and.model%score(x,real_labels)==1,'real-label classification scores')
  call require(.not.allocated(model%regression_estimator_).and..not.allocated(model%classifier_estimator_), &
    'generic tree fitted view is independent of legacy typed views')
  call require(copy%score(x,y)>.99_dp,'deep copied generic fitted model')
  prob=model%predict_proba(c);call require(all(abs(sum(prob,dim=2)-1)<1.e-14_dp),'tree sparse probabilities')
  call model%fit(x,y,forest);call require(all(model%get_support_indices()==[2]),'forest importances')
  call votes%fit(x,yi);importance=votes%feature_importances_
  votes%warm_start=.true.
  call model%fit(c,yi,votes);call require(all(model%get_support_indices()==[2]),'warm forest clone resets')
  call require(size(votes%estimators_)==7,'forest caller remains fitted')
  call require(all(votes%feature_importances_==importance),'forest prototype importances are preserved')
  rc%solver='lsqr';rc%tol=1.e-10_dp
  call model%fit(a,yi,rc);margin=model%decision_function(c)
  call require(size(margin,2)==1.and.model%score(x,yi)>.9_dp,'ridge classifier sparse responses')
  cv%cv=4;cv%min_features_to_select=1;cv%importance_getter='callback';cv%importance_function=>position_importance
  z=cv%fit_transform(a,y,reg)
  call require(cv%n_features_>=1.and.z%n_cols==cv%n_features_,'RFECV callback forwarded to fold models')
  call require(.not.allocated(reg%coef_),'callback regression prototype remains unchanged')
  kernel_classifier%kernel='linear';kernel_regressor%kernel='linear'
  call model%fit(a,yi,kernel_classifier)
  call require(model%n_features_==1.and.model%score(c,yi)>.9_dp,'sparse SVC coefficient storage')
  call model%fit(c,y,kernel_regressor)
  call require(model%n_features_==1.and.model%score(a,y)>.9_dp,'sparse SVR coefficient storage')
  model=rfe();model%n_features_to_select=5;call model%fit(x,yi,nb)
  call require(model%n_features_==5,'final fit does not request missing NB importance')
  print *,'General recursive selection: PASS'
contains
  subroutine position_importance(base,values)
    class(*),intent(in)::base
    real(dp),allocatable,intent(out)::values(:,:)
    integer::j
    select type(base)
    type is(ridge)
      values=reshape(base%coef_+[(real(j-1,dp)*.25_dp,j=1,size(base%coef_))],[1,size(base%coef_)])
    class default;error stop 'unexpected callback model'
    end select
  end subroutine
  subroutine wrong_size(base,values)
    class(*),intent(in)::base
    real(dp),allocatable,intent(out)::values(:,:)
    allocate(values(1,1));values=1
  end subroutine
end program
