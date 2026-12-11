! Raw adapter for sklearn 1.6.1 recursive multiresponse regression selection.
program reference_recursive_matrix_driver
  use sklearn,only:dp,rfe,rfecv,ridge,linear_regression,elastic_net,lasso,multi_task_elastic_net,multi_task_lasso, &
    decision_tree_regressor,random_forest_regressor,pipeline,grid_search_cv,param,csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  use sklearn_matrix_regression,only:predict_matrix_regressor
  use sklearn_metrics,only:mean_absolute_error
  implicit none
  class(rfe),allocatable::model
  class(*),allocatable::base
  type(rfe)::single
  type(rfecv)::cross
  type(ridge)::reg,tail
  type(linear_regression)::ols
  type(elastic_net)::enet
  type(lasso)::l1
  type(multi_task_elastic_net)::task
  type(multi_task_lasso)::task_l1
  type(decision_tree_regressor)::tree
  type(random_forest_regressor)::forest
  type(pipeline)::chain
  type(grid_search_cv)::search
  type(csr_matrix)::a,q,selected
  type(csc_matrix)::c,cq
  real(dp),allocatable::x(:,:),z(:,:),y(:,:),truth(:,:),w(:),sw(:),qw(:),fit_weight(:),cv_weight(:)
  real(dp),allocatable::prediction(:,:),transformed(:,:),training(:,:),mean(:),std(:),splits(:,:)
  integer,allocatable::counts(:)
  integer::n,p,m,k,kind,storage,use_cv,weighted,score_weighted,role,operation,callback,nfold,i,u,o,stage,axis,public_weight_flag
  real(dp)::score,weighted_score,delegated
  logical::public_weighted
  character(64)::scoring
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,k,kind,storage,use_cv,weighted,score_weighted,role,operation,callback,nfold,public_weight_flag
  read(u,'(a)')scoring
  public_weighted=public_weight_flag==1
  allocate(x(n,p),z(m,p),y(n,k),truth(m,k),w(n),sw(n),qw(m))
  read(u,*)w;read(u,*)sw;read(u,*)qw
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,n;read(u,*)y(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  do i=1,m;read(u,*)truth(i,:);enddo
  single%n_features_to_select=3;single%step=2;cross%min_features_to_select=1;cross%step=2;cross%cv=3
  cross%scoring=scoring
  if(callback>0)cross%matrix_score_function=>custom_score
  if(nfold>=0)then
    allocate(cross%cv_splits(nfold))
    do i=1,nfold
      read(u,*)stage,axis;allocate(cross%cv_splits(i)%train(stage),cross%cv_splits(i)%test(axis))
      if(stage>0)read(u,*)cross%cv_splits(i)%train
      if(axis>0)read(u,*)cross%cv_splits(i)%test
    enddo
  endif
  close(u)
  reg%alpha=.4_dp;reg%solver='lsqr';reg%tol=1.e-10_dp;reg%max_iter=1000
  tail=reg;tail%alpha=.3_dp
  enet%alpha=.02_dp;enet%l1_ratio=.6_dp;enet%tol=1.e-10_dp;enet%max_iter=10000;enet%warm_start=.true.
  l1%alpha=.02_dp;l1%tol=1.e-10_dp;l1%max_iter=10000;l1%warm_start=.true.
  task%alpha=.02_dp;task%l1_ratio=.6_dp;task%tol=1.e-9_dp;task%max_iter=5000;task%warm_start=.true.
  task_l1%alpha=.02_dp;task_l1%tol=1.e-9_dp;task_l1%max_iter=5000;task_l1%warm_start=.true.
  tree%max_depth=4;tree%random_state=7
  forest%n_estimators=5;forest%max_depth=4;forest%random_state=7;forest%bootstrap=.false.;call forest%set_max_features(1._dp)
  select case(kind)
  case(0);allocate(base,source=reg)
  case(1);allocate(base,source=ols)
  case(2);allocate(base,source=enet)
  case(3);allocate(base,source=task)
  case(4);allocate(base,source=tree)
  case(5);allocate(base,source=forest)
  case(6);allocate(base,source=l1)
  case(7);allocate(base,source=task_l1)
  end select
  if(use_cv==1)then
    allocate(model,source=cross)
  else
    allocate(model,source=single)
  endif
  allocate(model%estimator,source=base)
  if(weighted==1)fit_weight=w
  if(score_weighted==1)cv_weight=sw
  a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q)
  if(role==0)then
    select case(storage)
    case(0)
      if(operation==1)then
        training=model%fit_transform(x,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      else
        call model%fit(x,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      endif
    case(1)
      if(operation==1)then
        selected=model%fit_transform(a,y,sample_weight=fit_weight,cv_sample_weight=cv_weight);training=selected%to_dense()
      else
        call model%fit(a,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      endif
    case(2)
      if(operation==1)then
        selected=model%fit_transform(c,y,sample_weight=fit_weight,cv_sample_weight=cv_weight);training=selected%to_dense()
      else
        call model%fit(c,y,sample_weight=fit_weight,cv_sample_weight=cv_weight)
      endif
    end select
  else
    if(role==1.or.role==2.or.role==4)then
      allocate(chain%steps(merge(2,1,role==2)));chain%steps(1)%name='select';allocate(chain%steps(1)%model,source=model)
      if(role==2)then
        chain%steps(2)%name='reg';allocate(chain%steps(2)%model,source=tail)
      endif
    endif
    if(role>=3)then
      if(role==4)then
        allocate(search%estimator,source=chain)
      else
        allocate(search%estimator,source=model)
      endif
      search%cv=3;search%scoring='r2'
      allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
      search%param_grid(1)%axes(1)%name='n_features_to_select'
      if(use_cv==1)search%param_grid(1)%axes(1)%name='min_features_to_select'
      if(role==4)search%param_grid(1)%axes(1)%name='select__'//search%param_grid(1)%axes(1)%name
      search%param_grid(1)%axes(1)%values=[param(2),param(3)]
      call search%fit(x,y);prediction=search%predict_matrix(z);delegated=search%score(z,truth)
      if(role==4)then
        select type(fitted=>search%best_estimator_)
        type is(pipeline)
          select type(child=>fitted%steps(1)%model)
          class is(rfe);model=child
          end select
        end select
      else
        select type(fitted=>search%best_estimator_)
        class is(rfe);model=fitted
        end select
      endif
    else
      if(storage==0)then
        call chain%fit(x,y);prediction=chain%predict_matrix(z);delegated=chain%score(z,truth)
      else
        call chain%fit(a,y);prediction=chain%predict_matrix(q);delegated=chain%score(q,truth)
      endif
      select type(child=>chain%steps(1)%model)
      class is(rfe);model=child
      end select
    endif
  endif
  select case(storage)
  case(0)
    transformed=model%transform(z)
    if(role==0)prediction=model%predict_matrix(z)
    score=model%score(z,truth)
    if(public_weighted)weighted_score=model%score(z,truth,qw)
  case(1)
    selected=model%transform(q);transformed=selected%to_dense()
    if(role==0)prediction=model%predict_matrix(q)
    score=model%score(q,truth)
    if(public_weighted)weighted_score=model%score(q,truth,qw)
  case(2)
    selected=model%transform(cq);transformed=selected%to_dense()
    if(role==0)prediction=model%predict_matrix(cq)
    score=model%score(cq,truth)
    if(public_weighted)weighted_score=model%score(cq,truth,qw)
  end select
  allocate(counts(0),mean(0),std(0),splits(0,0))
  select type(model)
  class is(rfecv)
    counts=model%cv_results_%n_features;mean=model%cv_results_%mean_test_score
    std=model%cv_results_%std_test_score;splits=model%cv_results_%split_test_score
  end select
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)model%n_features_;write(o,*)merge(1,0,model%support_);write(o,*)model%ranking_
  do i=1,m;write(o,'(*(es25.17e3,1x))')prediction(i,:);enddo
  do i=1,m;write(o,'(*(es25.17e3,1x))')transformed(i,:);enddo
  write(o,'(es25.17e3)')score
  if(public_weighted)write(o,'(es25.17e3)')weighted_score
  write(o,*)size(counts);write(o,*)counts;write(o,'(*(es25.17e3,1x))')mean;write(o,'(*(es25.17e3,1x))')std
  do i=1,size(counts);write(o,'(*(es25.17e3,1x))')splits(i,:);enddo
  if(operation==1)then
    do i=1,n;write(o,'(*(es25.17e3,1x))')training(i,:);enddo
  endif
  if(role>0)write(o,'(es25.17e3)')delegated
  if(role>=3)then
    write(o,*)search%best_index_;write(o,'(es25.17e3)')search%best_score_
    write(o,'(*(es25.17e3,1x))')search%cv_results_%mean_test_score
    write(o,*)search%cv_results_%rank_test_score
  endif
  close(o)
contains
  real(dp)function custom_score(base,y,x,stored,sample_weight)result(value)
    class(*),intent(in)::base
    real(dp),intent(in)::y(:,:)
    real(dp),optional,intent(in)::x(:,:),sample_weight(:)
    type(csr_matrix),optional,intent(in)::stored
    real(dp),allocatable::prediction(:,:)
    integer::width
    logical::public_model
    if(callback==2)then
      value=42;return
    endif
    public_model=.false.
    if(present(stored))then
      width=stored%n_cols
    else
      width=size(x,2)
    endif
    select type(base)
    class is(rfe)
      public_model=.true.
      if(present(stored))then
        prediction=base%predict_matrix(stored)
      else
        prediction=base%predict_matrix(x)
      endif
    class default
      if(present(stored))then
        prediction=predict_matrix_regressor(base,stored)
      else
        prediction=predict_matrix_regressor(base,x)
      endif
    end select
    value=-mean_absolute_error(y,prediction,sample_weight=sample_weight)-.001_dp*width
    if(public_model)value=value+.125_dp
  end function
end program
