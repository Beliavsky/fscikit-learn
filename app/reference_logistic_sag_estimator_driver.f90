program reference_logistic_sag_estimator_driver
  use sklearn_common,only:dp
  use sklearn_linear_model,only:logistic_regression
  use sklearn_class_weight,only:class_weight_map
  use sklearn_sparse,only:csr_from_dense
  implicit none
  type(logistic_regression)::model
  type(class_weight_map)::mapping
  real(dp),allocatable::x(:,:),query(:,:),weight(:),prob(:,:),z(:,:)
  integer,allocatable::y(:),pred(:)
  integer::n,p,nq,intercept,storage,weighted,mode,mapsize,i,u
  character(1024)::path
  character(16)::solver,option
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  read(u,*)n,p,nq,intercept,storage,weighted,mode,mapsize,model%c,model%tol,model%max_iter
  read(u,*)model%multi_class
  allocate(x(n,p),query(nq,p),weight(n),y(n))
  do i=1,n
    read(u,*)x(i,:)
  end do
  do i=1,nq
    read(u,*)query(i,:)
  end do
  read(u,*)y;read(u,*)weight
  if(mode>=2)then
    allocate(mapping%labels(mapsize),mapping%weights(mapsize))
    if(mapsize>0)then
      read(u,*)mapping%labels;read(u,*)mapping%weights
    end if
    call model%set_class_weight(mapping)
  else if(mode==1)then
    call model%set_class_weight('balanced')
  end if
  call get_command_argument(2,solver);if(len_trim(solver)==0)solver='lbfgs'
  close(u);model%solver=solver;model%fit_intercept=intercept==1
  call get_command_argument(3,option);if(len_trim(option)>0)model%penalty=option
  call get_command_argument(4,option);if(len_trim(option)>0)model%dual=option=='true'
  call get_command_argument(5,option);if(len_trim(option)>0)read(option,*)model%random_state
  call get_command_argument(6,option);if(len_trim(option)>0)read(option,*)model%intercept_scaling
  call get_command_argument(7,option);if(len_trim(option)>0)read(option,*)model%l1_ratio
  if(mod(storage,2)==0)then
    if(weighted==1)then
      call model%fit(x,y,weight)
    else
      call model%fit(x,y)
    end if
  else
    if(weighted==1)then
      call model%fit(csr_from_dense(x),y,weight)
    else
      call model%fit(csr_from_dense(x),y)
    end if
  end if
  if(storage<2)then
    prob=model%predict_proba(query);z=model%decision_function(query);pred=model%predict(query)
  else
    prob=model%predict_proba(csr_from_dense(query));z=model%decision_function(csr_from_dense(query));pred=model%predict(csr_from_dense(query))
  end if
  write(*,*)model%n_iter_,merge(1,0,model%converged_),size(model%classes_)
  write(*,*)trim(model%multi_class_used_)
  write(*,*)model%n_iter_per_class_
  write(*,*)model%classes_
  write(*,'(*(es26.17e3,1x))')model%coef_
  write(*,'(*(es26.17e3,1x))')model%intercept_
  write(*,'(*(es26.17e3,1x))')z
  write(*,'(*(es26.17e3,1x))')prob
  write(*,*)pred
  write(*,*)merge(1,0,model%converged_per_class_)
end program
