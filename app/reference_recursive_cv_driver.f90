program reference_recursive_cv_driver
  use sklearn_common,only:dp,require
  use sklearn_recursive_selection,only:rfecv
  use sklearn_recursive_bases,only:recursive_labels,recursive_regression
  use sklearn_linear_model,only:ridge,logistic_regression,poisson_regressor
  use sklearn_ridge_classification,only:ridge_classifier
  use sklearn_ensemble,only:random_forest_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_feature_extraction,only:feature_string
  use sklearn_metrics,only:mean_absolute_error,f1_score
  use sklearn_pipeline,only:pipeline
  use sklearn_search,only:grid_search_cv
  use sklearn_parameter_space,only:param
  implicit none
  type(rfecv)::model,observed
  type(ridge)::reg
  type(logistic_regression)::lr
  type(poisson_regressor)::glm
  type(ridge_classifier)::rc
  type(random_forest_classifier)::forest
  type(pipeline)::pipe
  type(grid_search_cv)::search
  type(csr_matrix)::a
  type(csc_matrix)::b
  type(feature_string),allocatable::names(:)
  real(dp),allocatable::x(:,:),z(:,:),y(:),truth(:),w(:),sw(:),qw(:),fit_weight(:),cv_weight(:),training(:,:),pred(:)
  integer,allocatable::labels(:),targets(:)
  integer::n,p,m,kind,storage,nfold,weighted,score_weighted,integer_target,operation,role,callback_kind,public_weighted,i,j,u,o,nt,nq
  character(1024)::input,output
  character(80)::scoring
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,kind,storage,nfold,weighted,score_weighted,integer_target,operation,role,callback_kind,public_weighted
  read(u,'(a)')scoring
  allocate(x(n,p),z(m,p),y(n),truth(m),w(n),sw(n),qw(m))
  read(u,*)y;read(u,*)truth;read(u,*)w;read(u,*)sw;read(u,*)qw
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  model%cv=3;model%step=2;model%scoring=scoring
  if(nfold>=0)then
    allocate(model%cv_splits(nfold))
    do i=1,nfold
      read(u,*)nt,nq
      allocate(model%cv_splits(i)%train(nt),model%cv_splits(i)%test(nq))
      if(nt>0)read(u,*)model%cv_splits(i)%train
      if(nq>0)read(u,*)model%cv_splits(i)%test
    enddo
  endif
  close(u)
  reg%alpha=.1_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  lr%c=.8_dp;lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  glm%alpha=.1_dp;glm%tol=1.e-10_dp;glm%max_iter=100
  rc%alpha=.3_dp;rc%solver='lsqr';rc%tol=1.e-10_dp;rc%max_iter=1000
  forest%n_estimators=7;forest%max_depth=3;forest%random_state=17
  select case(kind)
  case(0);allocate(model%estimator,source=reg)
  case(1,2);allocate(model%estimator,source=lr)
  case(3);allocate(model%estimator,source=glm)
  case(4);allocate(model%estimator,source=rc)
  case(5);allocate(model%estimator,source=forest)
  end select
  if(callback_kind>0)model%score_function=>custom_score
  if(weighted==1)fit_weight=w
  if(score_weighted==1)cv_weight=sw
  a=csr_from_dense(x);b=csc_from_csr(a);targets=nint(y)
  if(role==0)then
    if(storage==0)then
      if(operation==1)then
        if(integer_target==1)then
          training=model%fit_transform(x,targets,sample_weight=fit_weight,cv_sample_weight=cv_weight)
        else
          training=model%fit_transform(x,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
        endif
      else if(integer_target==1)then
        call model%fit(x,targets,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      else
        call model%fit(x,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      endif
    else if(storage==1)then
      if(integer_target==1)then
        call model%fit(a,targets,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      else
        call model%fit(a,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      endif
    else
      if(integer_target==1)then
        call model%fit(b,targets,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      else
        call model%fit(b,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      endif
    endif
    observed=model
  else
    if(role==1.or.role==3)then
      allocate(pipe%steps(1));pipe%steps(1)%name='select';allocate(pipe%steps(1)%model,source=model)
    endif
    if(role==1)then
      call pipe%fit(x,y,fit_weight)
    else
      if(role==2)then
        allocate(search%estimator,source=model)
      else
        allocate(search%estimator,source=pipe)
      endif
      allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
      search%param_grid(1)%axes(1)%name='min_features_to_select'
      if(role==3)search%param_grid(1)%axes(1)%name='select__min_features_to_select'
      search%param_grid(1)%axes(1)%values=[param(1),param(2)];search%cv=3;search%scoring='auto'
      call search%fit(x,y,fit_weight)
      if(role==2)then
        select type(best=>search%best_estimator_)
        type is(rfecv);observed=best
        end select
      else
        select type(best=>search%best_estimator_)
        type is(pipeline);pipe=best
        end select
      endif
    endif
    if(role/=2)then
      select type(child=>pipe%steps(1)%model)
      type is(rfecv);observed=child
      end select
    endif
  endif
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)observed%n_features_;write(o,*)merge(1,0,observed%support_);write(o,*)observed%ranking_
  call matrix(observed%transform(z))
  if(kind==0.or.kind==3)then
    write(o,'(*(es25.16e3,1x))')observed%predict(z)
  else
    write(o,*)observed%predict_classes(z)
  endif
  write(o,'(es25.16e3)')observed%score(z,truth)
  if(public_weighted==1)write(o,'(es25.16e3)')observed%score(z,truth,qw)
  write(o,*)size(observed%cv_results_%n_features);write(o,*)observed%cv_results_%n_features
  write(o,'(*(es25.16e3,1x))')observed%cv_results_%mean_test_score
  write(o,'(*(es25.16e3,1x))')observed%cv_results_%std_test_score;call matrix(observed%cv_results_%split_test_score)
  if(operation==1)call matrix(training)
  if(role>0)then
    if(role==1.or.role==3)then
      write(o,'(es25.16e3)')pipe%score(z,truth)
    else
      write(o,'(es25.16e3)')search%score(z,truth)
    endif
  endif
  if(role>=2)then
    write(o,*)search%best_index_;write(o,'(es25.16e3)')search%best_score_
    write(o,'(*(es25.16e3,1x))')search%cv_results_%mean_test_score(:,1)
    write(o,*)search%cv_results_%rank_test_score(:,1)
  endif
  close(o)
contains
  subroutine matrix(v)
    real(dp),intent(in)::v(:,:)
    integer::i
    do i=1,size(v,1);write(o,'(*(es25.16e3,1x))')v(i,:);enddo
  end subroutine
  real(dp)function custom_score(estimator,x,stored,yr,yi,sample_weight)result(value)
    class(*),intent(in)::estimator
    real(dp),optional,intent(in)::x(:,:),yr(:),sample_weight(:)
    integer,optional,intent(in)::yi(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::values(:)
    integer,allocatable::guesses(:)
    integer::width
    logical::selector
    if(callback_kind==2)then
      value=42;return
    endif
    if(present(stored))then
      width=stored%n_cols
    else
      width=size(x,2)
    endif
    selector=.false.
    select type(estimator)
    class is(rfecv)
      selector=.true.
      if(present(yi))then
        if(present(stored))then
          guesses=estimator%predict_classes(stored)
        else
          guesses=estimator%predict_classes(x)
        endif
      else
        if(present(stored))then
          values=estimator%predict(stored)
        else
          values=estimator%predict(x)
        endif
      endif
    class default
      if(present(yi))then
        guesses=recursive_labels(estimator,x,stored)
      else
        values=recursive_regression(estimator,x,stored)
      endif
    end select
    if(present(yi))then
      value=f1_score(yi,guesses,average='macro',sample_weight=sample_weight)
    else
      value=-mean_absolute_error(yr,values,sample_weight=sample_weight)
    endif
    value=value-.001_dp*width
    if(selector)value=value+.125_dp
  end function
end program
