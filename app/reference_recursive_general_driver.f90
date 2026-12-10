program reference_recursive_general_driver
  use sklearn_common,only:dp
  use sklearn_recursive_selection,only:rfe,rfecv
  use sklearn_recursive_bases,only:recursive_importances
  use sklearn_linear_model,only:ridge
  use sklearn_tree,only:decision_tree_regressor,extra_tree_regressor,decision_tree_classifier,extra_tree_classifier
  use sklearn_ensemble,only:random_forest_regressor,extra_trees_regressor,random_forest_classifier,extra_trees_classifier
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_svm,only:linear_svc,linear_svr,svc,svr,nu_svc,nu_svr
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  class(*),allocatable::base
  class(rfe),allocatable::model
  type(rfe)::single
  type(rfecv)::cross
  type(csr_matrix)::a,q,zs
  type(csc_matrix)::c,cq,inverse
  real(dp),allocatable::x(:,:),z(:,:),y(:),truth(:),mapped(:,:),restored(:,:),values(:,:),importance(:)
  integer,allocatable::yi(:)
  integer::n,p,m,kind,classes,storage,use_cv,target,cv,getter,proba,decision,target_kind,u,o,i
  real(dp)::step,score
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,kind,classes,storage,use_cv,target,step,cv,getter,proba,decision,target_kind
  allocate(x(n,p),z(m,p),y(n),truth(m));read(u,*)y;read(u,*)truth
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  close(u)
  select case(kind)
  case(0);allocate(ridge::base)
  case(1);allocate(decision_tree_regressor::base)
  case(2);allocate(extra_tree_regressor::base)
  case(3);allocate(random_forest_regressor::base)
  case(4);allocate(extra_trees_regressor::base)
  case(5);allocate(decision_tree_classifier::base)
  case(6);allocate(extra_tree_classifier::base)
  case(7);allocate(random_forest_classifier::base)
  case(8);allocate(extra_trees_classifier::base)
  case(9);allocate(sgd_regressor::base)
  case(10);allocate(sgd_classifier::base)
  case(11);allocate(ridge_classifier::base)
  case(12);allocate(linear_svc::base)
  case(13);allocate(linear_svr::base)
  case(14);allocate(svc::base)
  case(15);allocate(svr::base)
  case(16);allocate(gaussian_nb::base)
  case(17);allocate(nu_svc::base)
  case(18);allocate(nu_svr::base)
  end select
  select type(base)
  type is(ridge);base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-10_dp;base%max_iter=1000
  class is(decision_tree_regressor);base%random_state=7;base%max_depth=4
  class is(decision_tree_classifier);base%random_state=7;base%max_depth=4
  class is(random_forest_regressor)
    base%n_estimators=7;base%random_state=7;base%max_depth=4;call base%set_max_features(1._dp)
  class is(random_forest_classifier)
    base%n_estimators=7;base%random_state=7;base%max_depth=4;call base%set_max_features(1._dp)
  type is(sgd_regressor)
    base%random_state=7;base%shuffle=.true.;base%max_iter=300;base%tol=-1
  type is(sgd_classifier)
    base%random_state=7;base%shuffle=.true.;base%max_iter=300;base%tol=-1;base%loss='log_loss'
  type is(ridge_classifier);base%alpha=.7_dp;base%solver='lsqr';base%tol=1.e-10_dp;base%max_iter=1000
  type is(linear_svc);base%c=.7_dp;base%dual='false';base%tol=1.e-10_dp;base%max_iter=5000;base%random_state=7
  type is(linear_svr);base%c=.7_dp;base%dual='false';base%tol=1.e-10_dp;base%max_iter=5000;base%random_state=7;base%loss='squared_epsilon_insensitive'
  type is(svc);base%c=.7_dp;base%kernel='linear';base%tol=1.e-8_dp
  type is(svr);base%c=.7_dp;base%kernel='linear';base%tol=1.e-8_dp
  type is(nu_svc);base%nu=.4_dp;base%kernel='linear';base%tol=1.e-8_dp
  type is(nu_svr);base%c=.7_dp;base%nu=.4_dp;base%kernel='linear';base%tol=1.e-8_dp
  end select
  single%n_features_to_select=target;single%step=step
  cross%min_features_to_select=target;cross%step=step;cross%cv=cv
  if(use_cv==1)then
    allocate(model,source=cross)
  else
    allocate(model,source=single)
  endif
  select case(getter)
  case(1);model%importance_getter='coef_'
  case(2);model%importance_getter='feature_importances_'
  case(3);model%importance_getter='callback';model%importance_function=>position_importance
  end select
  a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q);yi=nint(y)
  select case(storage)
  case(0)
    if(target_kind==1)then
      call model%fit(x,yi,base)
    else
      call model%fit(x,y,base)
    endif
    mapped=model%transform(z);restored=model%inverse_transform(mapped)
  case(1)
    if(target_kind==1)then
      call model%fit(a,yi,base)
    else
      call model%fit(a,y,base)
    endif
    zs=model%transform(q);mapped=zs%to_dense();inverse=model%inverse_transform(zs);restored=inverse%to_dense()
  case(2)
    if(target_kind==1)then
      call model%fit(c,yi,base)
    else
      call model%fit(c,y,base)
    endif
    zs=model%transform(cq);mapped=zs%to_dense();inverse=model%inverse_transform(zs);restored=inverse%to_dense()
  end select
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)model%n_features_in_,model%n_features_;write(o,*)merge(1,0,model%support_);write(o,*)model%ranking_
  call matrix(mapped);call matrix(restored)
  if(kind/=16)then
    importance=recursive_importances(model%estimator_,model%importance_getter,model%importance_function)
    write(o,'(*(es25.16e3,1x))')importance
  endif
  if(classes==0)then
    if(storage==0)then
      write(o,'(*(es25.16e3,1x))')model%predict(z);score=model%score(z,truth)
    else
      write(o,'(*(es25.16e3,1x))')model%predict(q);score=model%score(q,truth)
    endif
  else
    if(storage==0)then
      write(o,*)model%predict_classes(z);score=model%score(z,nint(truth))
    else
      write(o,*)model%predict_classes(q);score=model%score(q,nint(truth))
    endif
  endif
  write(o,'(es25.16e3)')score
  if(proba==1)then
    if(storage==0)then
      values=model%predict_proba(z)
    else
      values=model%predict_proba(q)
    endif
    call matrix(values)
  endif
  if(decision==1)then
    if(storage==0)then
      values=model%decision_function(z)
    else
      values=model%decision_function(q)
    endif
    call matrix(values)
  endif
  select type(model)
  type is(rfecv)
    write(o,*)size(model%cv_results_%n_features);write(o,*)model%cv_results_%n_features
    write(o,'(*(es25.16e3,1x))')model%cv_results_%mean_test_score
    write(o,'(*(es25.16e3,1x))')model%cv_results_%std_test_score;call matrix(model%cv_results_%split_test_score)
  end select
  close(o)
contains
  subroutine matrix(v)
    real(dp),intent(in)::v(:,:)
    integer::i
    do i=1,size(v,1);write(o,'(*(es25.16e3,1x))')v(i,:);enddo
  end subroutine
  subroutine position_importance(estimator,values)
    class(*),intent(in)::estimator
    real(dp),allocatable,intent(out)::values(:,:)
    integer::j
    select type(estimator)
    type is(ridge);values=reshape(estimator%coef_+[(real(j-1,dp)*.25_dp,j=1,size(estimator%coef_))],[1,size(estimator%coef_)])
    class default;error stop 'unexpected callback model'
    end select
  end subroutine
end program
