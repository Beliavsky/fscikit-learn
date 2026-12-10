program reference_recursive_sparse_driver
  use sklearn_common,only:dp
  use sklearn_recursive_selection,only:rfe,rfecv
  use sklearn_linear_model,only:linear_regression,ridge,elastic_net,lasso,logistic_regression
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  type(rfe)::single
  type(rfecv)::cross
  class(rfe),allocatable::model
  type(linear_regression)::ols
  type(ridge)::reg
  type(elastic_net)::enet
  type(lasso)::l1
  type(logistic_regression)::lr
  class(linear_regression),allocatable::estimator
  type(csr_matrix)::a,q,mapped
  type(csc_matrix)::c,cq,inverse
  real(dp),allocatable::x(:,:),z(:,:),y(:),truth(:),values(:,:),restored(:,:),prob(:,:),margin(:,:)
  integer,allocatable::labels(:)
  integer::n,p,m,base,classes,storage,use_cv,i,j,u,o,target,cv
  real(dp)::step,score
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,base,classes,storage,use_cv,target,step,cv
  allocate(x(n,p),z(m,p),y(n),truth(m));read(u,*)y;read(u,*)truth
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  close(u)
  if(use_cv==1)then
    cross%cv=cv;cross%min_features_to_select=target;cross%step=step
    allocate(model,source=cross)
  else
    single%n_features_to_select=target;single%step=step;allocate(model,source=single)
  endif
  reg%solver='lsqr';reg%alpha=.7_dp;reg%tol=1.e-10_dp;reg%max_iter=1000
  enet%alpha=.05_dp;enet%l1_ratio=.4_dp;enet%tol=1.e-11_dp;enet%max_iter=10000
  l1%alpha=.08_dp;l1%tol=1.e-11_dp;l1%max_iter=10000
  lr%c=.8_dp;lr%solver='lbfgs';lr%tol=1.e-10_dp;lr%max_iter=500
  select case(base)
  case(0);allocate(estimator,source=ols)
  case(1);allocate(estimator,source=reg)
  case(2);allocate(estimator,source=enet)
  case(3);allocate(estimator,source=l1)
  end select
  a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q)
  if(classes==0)then
    select case(storage)
    case(0);call model%fit(x,y,estimator)
    case(1);call model%fit(a,y,estimator)
    case(2);call model%fit(c,y,estimator)
    end select
  else
    labels=nint(y)
    select case(storage)
    case(0);call model%fit(x,labels,lr)
    case(1);call model%fit(a,labels,lr)
    case(2);call model%fit(c,labels,lr)
    end select
  endif
  select case(storage)
  case(0);values=model%transform(z);restored=model%inverse_transform(values)
  case(1);mapped=model%transform(q);values=mapped%to_dense();inverse=model%inverse_transform(mapped);restored=inverse%to_dense()
  case(2);mapped=model%transform(cq);values=mapped%to_dense();inverse=model%inverse_transform(mapped);restored=inverse%to_dense()
  end select
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)model%n_features_in_,model%n_features_
  write(o,*)merge(1,0,model%support_);write(o,*)model%ranking_
  call write_matrix(values);call write_matrix(restored)
  if(classes==0)then
    write(o,'(*(es25.16e3,1x))')model%regression_estimator_%coef_
    write(o,'(es25.16e3)')model%regression_estimator_%intercept_
    select case(storage)
    case(0);write(o,'(*(es25.16e3,1x))')model%predict(z);score=model%score(z,truth)
    case(1);write(o,'(*(es25.16e3,1x))')model%predict(q);score=model%score(q,truth)
    case(2);write(o,'(*(es25.16e3,1x))')model%predict(cq);score=model%score(cq,truth)
    end select
  else
    write(o,*)model%classifier_estimator_%classes_
    call write_matrix(model%classifier_estimator_%coef_)
    write(o,'(*(es25.16e3,1x))')model%classifier_estimator_%intercept_
    select case(storage)
    case(0)
      write(o,*)model%predict_classes(z);prob=model%predict_proba(z);margin=model%decision_function(z);score=model%score(z,nint(truth))
    case(1)
      write(o,*)model%predict_classes(q);prob=model%predict_proba(q);margin=model%decision_function(q);score=model%score(q,nint(truth))
    case(2)
      write(o,*)model%predict_classes(cq);prob=model%predict_proba(cq);margin=model%decision_function(cq);score=model%score(cq,nint(truth))
    end select
    call write_matrix(prob);call write_matrix(margin)
  endif
  write(o,'(es25.16e3)')score
  select type(model)
  type is(rfecv)
    write(o,*)size(model%cv_results_%n_features)
    write(o,*)model%cv_results_%n_features
    write(o,'(*(es25.16e3,1x))')model%cv_results_%mean_test_score
    write(o,'(*(es25.16e3,1x))')model%cv_results_%std_test_score
    call write_matrix(model%cv_results_%split_test_score)
  end select
  close(o)
contains
  subroutine write_matrix(v)
    real(dp),intent(in)::v(:,:)
    integer::row
    do row=1,size(v,1);write(o,'(*(es25.16e3,1x))')v(row,:);enddo
  end subroutine
end program
