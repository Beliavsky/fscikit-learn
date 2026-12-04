program reference_logistic_estimator_lbfgs_driver
  use sklearn_common,only:dp
  use sklearn_linear_model,only:logistic_regression
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(logistic_regression)::model
  real(dp),allocatable::x(:,:),query(:,:),weight(:),z(:,:),prob(:,:)
  integer,allocatable::y(:),predicted(:)
  integer::n,p,nq,intercept,storage,weighted,penalty,solver,i,u
  real(dp)::score
  character(1024)::path
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  read(u,*)n,p,nq,intercept,storage,weighted,penalty,solver,model%c,model%tol,model%max_iter
  allocate(x(n,p),query(nq,p),weight(n),y(n))
  do i=1,n
    read(u,*)x(i,:)
  end do
  do i=1,nq
    read(u,*)query(i,:)
  end do
  read(u,*)y;read(u,*)weight;close(u)
  model%fit_intercept=intercept==1;model%solver='lbfgs'
  if(solver<0)model%solver='bad'
  model%penalty='l2';if(penalty==1)model%penalty='none'
  if(penalty<0)model%penalty='l1'
  if(mod(storage,2)==0)then
    if(weighted==1)then
      call model%fit(x,y,weight)
    else
      call model%fit(x,y)
    end if
    score=model%score(x,y)
  else
    if(weighted==1)then
      call model%fit(csr_from_dense(x),y,weight)
    else
      call model%fit(csr_from_dense(x),y)
    end if
    score=model%score(csr_from_dense(x),y)
  end if
  if(storage<2)then
    z=model%decision_function(query);prob=model%predict_proba(query);predicted=model%predict(query)
  else
    z=model%decision_function(csr_from_dense(query));prob=model%predict_proba(csr_from_dense(query));predicted=model%predict(csr_from_dense(query))
  end if
  write(*,*)model%n_iter_,merge(1,0,model%converged_),size(model%classes_)
  write(*,*)trim(model%solver_used_)
  write(*,*)model%classes_
  write(*,'(*(es26.17e3,1x))')model%coef_
  write(*,'(*(es26.17e3,1x))')model%intercept_
  write(*,'(*(es26.17e3,1x))')z
  write(*,'(*(es26.17e3,1x))')prob
  write(*,*)predicted
  write(*,'(*(es26.17e3,1x))')score
  write(*,*)trim(model%optimization_message_)
end program
