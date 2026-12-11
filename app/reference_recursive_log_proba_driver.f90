! Raw response adapter for sklearn 1.6.1 RFE/RFECV.predict_log_proba.
program reference_recursive_log_proba_driver
  use sklearn,only:dp,rfe,rfecv,logistic_regression,gaussian_nb,decision_tree_classifier, &
    csr_matrix,csr_from_dense,csc_matrix,csc_from_csr
  implicit none
  class(rfe),allocatable::model
  type(rfe)::single
  type(rfecv)::cross
  type(logistic_regression)::lr
  type(gaussian_nb)::nb
  type(decision_tree_classifier)::tree
  type(csr_matrix)::a,q
  type(csc_matrix)::c,cq
  real(dp),allocatable::x(:,:),z(:,:),w(:),logs(:,:),prob(:,:)
  integer,allocatable::y(:)
  integer::n,p,m,kind,use_cv,storage,weighted,i,u,o
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,kind,use_cv,storage,weighted
  allocate(x(n,p),z(m,p),y(n));read(u,*)y
  if(weighted==1)then
    allocate(w(n));read(u,*)w
  endif
  do i=1,n;read(u,*)x(i,:);enddo
  do i=1,m;read(u,*)z(i,:);enddo
  close(u)
  single%n_features_to_select=2;single%step=2
  cross%min_features_to_select=1;cross%step=2;cross%cv=3
  if(use_cv==1)then
    allocate(model,source=cross)
  else
    allocate(model,source=single)
  endif
  lr%c=.8_dp;lr%solver='lbfgs';lr%max_iter=500;lr%tol=1.e-10_dp
  tree%random_state=7;tree%max_depth=3
  select case(mod(kind,3))
  case(0);allocate(model%estimator,source=lr)
  case(1);allocate(model%estimator,source=tree)
  case(2)
    allocate(model%estimator,source=nb)
    model%importance_getter='callback';model%importance_function=>position_importance
  end select
  select case(storage)
  case(0)
    call model%fit(x,y,sample_weight=w);logs=model%predict_log_proba(z);prob=model%predict_proba(z)
  case(1)
    a=csr_from_dense(x);q=csr_from_dense(z)
    call model%fit(a,y,sample_weight=w);logs=model%predict_log_proba(q);prob=model%predict_proba(q)
  case(2)
    a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q)
    call model%fit(c,y,sample_weight=w);logs=model%predict_log_proba(cq);prob=model%predict_proba(cq)
  end select
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)model%n_features_
  write(o,*)merge(1,0,model%support_)
  write(o,*)model%ranking_
  do i=1,m;write(o,'(*(es25.17e3,1x))')prob(i,:);enddo
  do i=1,m;write(o,'(*(es25.17e3,1x))')logs(i,:);enddo
  close(o)
contains
  subroutine position_importance(base,values)
    class(*),intent(in)::base
    real(dp),allocatable,intent(out)::values(:,:)
    integer::j
    select type(base)
    type is(gaussian_nb)
      values=reshape([(real(j,dp),j=1,size(base%theta_,2))],[1,size(base%theta_,2)])
    class default;error stop 'unexpected importance callback base'
    end select
  end subroutine
end program
