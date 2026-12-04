program reference_logistic_warm_driver
  use sklearn_common,only:dp
  use sklearn_linear_model,only:logistic_regression
  use sklearn_sparse,only:csr_from_dense
  use sklearn_class_weight,only:class_weight_map
  use sklearn_sgd_clone,only:reset_sgd_fit
  implicit none
  type(logistic_regression)::model
  type(class_weight_map)::mapping
  real(dp),allocatable::x(:,:),query(:,:),weight(:),prob(:,:),z(:,:)
  integer,allocatable::y(:),pred(:)
  integer::n,p,nq,stages,stage,intercept,storage,weighted,warm,reset,seed,mode,mapsize,i,u,v,rows,cols
  character(1024)::path
  character(16)::multi
  character(16)::solver
  call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
  call get_command_argument(3,solver);if(len_trim(solver)==0)solver='lbfgs'
  read(u,*)stages
  do stage=1,stages
    read(u,*)n,p,nq,intercept,storage,weighted,warm,reset,seed,mode,mapsize
    if(reset==1)call reset_sgd_fit(model)
    read(u,*)model%c,model%tol,model%max_iter
    read(u,*)multi
    model%solver=solver;model%multi_class=multi;model%fit_intercept=intercept==1;model%warm_start=warm==1
    allocate(x(n,p),query(nq,p),weight(n),y(n))
    do i=1,n
      read(u,*)x(i,:)
    end do
    do i=1,nq
      read(u,*)query(i,:)
    end do
    read(u,*)y;read(u,*)weight
    if(mode==2)then
      allocate(mapping%labels(mapsize),mapping%weights(mapsize));read(u,*)mapping%labels;read(u,*)mapping%weights
      call model%set_class_weight(mapping);deallocate(mapping%labels,mapping%weights)
    else if(mode==1)then
      call model%set_class_weight('balanced')
    else
      call model%set_class_weight('none')
    end if
    if(seed==1)then
      read(u,*)rows,cols
      if(allocated(model%coef_))deallocate(model%coef_)
      if(allocated(model%intercept_))deallocate(model%intercept_)
      allocate(model%coef_(rows,cols),model%intercept_(rows))
      do i=1,rows
        read(u,*)model%coef_(i,:)
      end do
      read(u,*)model%intercept_
    else if(seed==2)then
      if(allocated(model%coef_))deallocate(model%coef_)
    else if(seed==3)then
      if(allocated(model%intercept_))deallocate(model%intercept_)
    end if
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
    write(v,*)stage,model%n_iter_,size(model%classes_),size(model%coef_,1),size(model%coef_,2),size(model%n_iter_per_class_),size(z,2)
    write(v,*)model%classes_
    write(v,'(*(es26.17e3,1x))')model%coef_
    write(v,'(*(es26.17e3,1x))')model%intercept_
    write(v,'(*(es26.17e3,1x))')z
    write(v,'(*(es26.17e3,1x))')prob
    write(v,*)pred
    write(v,*)model%n_iter_per_class_
    flush(v)
    deallocate(x,query,weight,y)
  end do
  close(u);close(v)
end program
