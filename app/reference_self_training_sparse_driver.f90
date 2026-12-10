program reference_self_training_sparse_driver
  use sklearn,only:dp,self_training_classifier,kneighbors_classifier,logistic_regression,multinomial_nb
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  implicit none
  type(self_training_classifier)::model
  type(kneighbors_classifier)::knn
  type(logistic_regression)::lr
  type(multinomial_nb)::nb
  type(csr_matrix)::a,q
  type(csc_matrix)::c,cq
  class(*),allocatable::estimator
  real(dp),allocatable::x(:,:),z(:,:),w(:),prob(:,:),logs(:,:),decision(:,:)
  real(dp)::score
  integer,allocatable::y(:),truth(:),pred(:)
  integer::n,p,m,base,criterion,neighbors,distance,fit_storage,query_storage,i,u,o
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=u,file=trim(input),status='old')
  read(u,*)n,p,m,base,criterion,model%max_iter,model%k_best,neighbors,distance,model%threshold,fit_storage,query_storage
  allocate(x(n,p),z(m,p),w(m),y(n),truth(m));read(u,*)y;read(u,*)truth;read(u,*)w
  do i=1,n
    read(u,*)x(i,:)
  enddo
  do i=1,m
    read(u,*)z(i,:)
  enddo
  close(u)
  if(criterion==1)model%criterion='k_best'
  knn%n_neighbors=neighbors;if(distance==1)knn%weights='distance'
  lr%solver='lbfgs';lr%c=.8_dp;lr%tol=1.e-10_dp;lr%max_iter=500
  select case(base)
  case(0);allocate(estimator,source=nb)
  case(1);allocate(estimator,source=knn)
  case(2);allocate(estimator,source=lr)
  end select
  a=csr_from_dense(x);q=csr_from_dense(z);c=csc_from_csr(a);cq=csc_from_csr(q)
  if(fit_storage==1)then
    call model%fit(a,y,estimator)
  else
    call model%fit(c,y,estimator)
  endif
  select case(query_storage)
  case(0)
    pred=model%predict(z);prob=model%predict_proba(z);score=model%score(z,truth,w)
    if(base/=1)logs=model%predict_log_proba(z)
    if(base==2)decision=model%decision_function(z)
  case(1)
    pred=model%predict(q);prob=model%predict_proba(q);score=model%score(q,truth,w)
    if(base/=1)logs=model%predict_log_proba(q)
    if(base==2)decision=model%decision_function(q)
  case(2)
    pred=model%predict(cq);prob=model%predict_proba(cq);score=model%score(cq,truth,w)
    if(base/=1)logs=model%predict_log_proba(cq)
    if(base==2)decision=model%decision_function(cq)
  end select
  open(newunit=o,file=trim(output),status='replace')
  write(o,*)model%n_iter_;write(o,'(a)')trim(model%termination_condition_)
  write(o,*)model%classes_;write(o,*)model%transduction_;write(o,*)model%labeled_iter_;write(o,*)pred
  do i=1,m
    write(o,'(*(es25.16e3,1x))')prob(i,:)
  enddo
  if(allocated(logs))then
    do i=1,m
      write(o,'(*(es25.16e3,1x))')logs(i,:)
    enddo
  endif
  if(allocated(decision))then
    do i=1,m
      write(o,'(*(es25.16e3,1x))')decision(i,:)
    enddo
  endif
  write(o,'(es25.16e3)')score
  close(o)
end program
