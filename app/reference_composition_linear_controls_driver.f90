program reference_composition_linear_controls_driver
  use sklearn_common,only:dp
  use sklearn_linear_model,only:linear_regression,ridge
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_pipeline,only:pipeline
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(transformed_target_regressor),target::target_model
  type(pipeline),target::workflow
  class(*),allocatable::prototype
  class(*),pointer::leaf
  type(linear_regression)::ordinary
  type(ridge)::regularized
  type(standard_scaler)::scale
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),y(:,:),weights(:),used_weights(:),data(:),raw(:,:),pred(:,:),train(:,:),coef(:,:),bias(:)
  integer,allocatable::ptr(:),col(:),iterations(:)
  real(dp)::scores(2),tolerance
  integer::n,p,m,k,nz,nq,kind,trans,rank,weighted,input_storage,query_storage,graph,positive,intercept,solver,max_iter,alpha_mode,ios
  character(16)::solver_name
  character(16),parameter::solvers(8)=[character(16)::'auto','svd','cholesky','lsqr','sparse_cg','sag','saga','lbfgs']
  do
    read(*,*,iostat=ios)n,p,m,k,nz,nq,kind,trans,rank,weighted,input_storage,query_storage,graph,positive,intercept,solver,max_iter,alpha_mode,tolerance
    if(ios<0)exit
    if(ios/=0)error stop 'invalid composition linear control header'
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(y(n,k),weights(n));read(*,*)y;read(*,*)weights
    if(allocated(used_weights))deallocate(used_weights)
    if(weighted==1)used_weights=weights
    xd=x%to_dense();qd=q%to_dense();ordinary=linear_regression();regularized=ridge()
    ordinary%fit_intercept=intercept==1;ordinary%positive=positive==1
    regularized%fit_intercept=intercept==1;regularized%positive=positive==1
    regularized%solver=solvers(solver);regularized%max_iter=max_iter;regularized%tol=tolerance
    regularized%random_state=17;regularized%alpha=.3_dp
    if(alpha_mode==1)then
      regularized%alpha_per_target=[.01_dp,20._dp]
    end if
    if(allocated(prototype))deallocate(prototype)
    if(kind==0)then
      allocate(prototype,source=ordinary)
    else
      allocate(prototype,source=regularized)
    end if
    target_model=transformed_target_regressor();workflow=pipeline()
    allocate(target_model%regressor,source=prototype)
    if(trans==1)allocate(target_model%transformer,source=scale)
    if(graph==0)then
      call fit_target();leaf=>target_model%regressor_
    else
      allocate(workflow%steps(1));workflow%steps(1)%name='regression'
      if(graph==1)then
        allocate(workflow%steps(1)%model,source=prototype)
      else
        allocate(workflow%steps(1)%model,source=target_model)
      end if
      call fit_pipeline()
      select type(t=>workflow%steps(1)%model)
      type is(transformed_target_regressor);leaf=>t%regressor_
      class default;leaf=>t
      end select
    end if
    if(query_storage==0)then
      if(graph==0)then
        raw=target_model%transformed_predict(qd);pred=target_model%predict_matrix(qd);train=target_model%predict_matrix(xd)
        if(rank==1)then
          scores=[target_model%score(xd,y(:,1)),target_model%score(xd,y(:,1),weights)]
        else
          scores=[target_model%score(xd,y),target_model%score(xd,y,weights)]
        end if
      else
        pred=workflow%predict_matrix(qd);train=workflow%predict_matrix(xd)
        if(rank==1)then
          scores=[workflow%score(xd,y(:,1)),workflow%score(xd,y(:,1),weights)]
        else
          scores=[workflow%score(xd,y),workflow%score(xd,y,weights)]
        end if
        select type(t=>workflow%steps(1)%model)
        type is(transformed_target_regressor);raw=t%transformed_predict(qd)
        class default;raw=pred
        end select
      end if
    else
      if(graph==0)then
        raw=target_model%transformed_predict(q);pred=target_model%predict_matrix(q);train=target_model%predict_matrix(x)
        if(rank==1)then
          scores=[target_model%score(x,y(:,1)),target_model%score(x,y(:,1),weights)]
        else
          scores=[target_model%score(x,y),target_model%score(x,y,weights)]
        end if
      else
        pred=workflow%predict_matrix(q);train=workflow%predict_matrix(x)
        if(rank==1)then
          scores=[workflow%score(x,y(:,1)),workflow%score(x,y(:,1),weights)]
        else
          scores=[workflow%score(x,y),workflow%score(x,y,weights)]
        end if
        select type(t=>workflow%steps(1)%model)
        type is(transformed_target_regressor);raw=t%transformed_predict(q)
        class default;raw=pred
        end select
      end if
    end if
    if(allocated(iterations))deallocate(iterations)
    select type(t=>leaf)
    type is(ridge)
      coef=t%coef_matrix_;bias=t%intercepts_;solver_name=t%solver_;iterations=t%n_iter_
      ! Source Ridge squeezes singleton coefficient rows. Native matrix_target_
      ! separately retains input rank for its explicitly typed prediction API.
      write(*,'(*(i0,1x))')t%n_features_in_,t%n_targets_,merge(1,0,t%n_targets_>1),0,size(iterations)
    type is(linear_regression)
      coef=t%coef_matrix_;bias=t%intercepts_;solver_name='ols';allocate(iterations(0))
      write(*,'(*(i0,1x))')t%n_features_in_,t%n_targets_,merge(1,0,t%matrix_target_),t%rank_,0
    end select
    write(*,'(a)')trim(solver_name);write(*,'(*(i0,1x))')iterations
    call emit(coef);call emit(reshape(bias,[size(bias),1]));call emit(raw);call emit(pred);call emit(train)
    write(*,'(*(es25.17e3,1x))')scores
    deallocate(y,weights)
  end do
contains
  subroutine fit_target()
    if(input_storage==0)then
      if(rank==1)then
        call target_model%fit(xd,y(:,1),used_weights)
      else
        call target_model%fit(xd,y,used_weights)
      end if
    else
      if(rank==1)then
        call target_model%fit(x,y(:,1),used_weights)
      else
        call target_model%fit(x,y,used_weights)
      end if
    end if
  end subroutine
  subroutine fit_pipeline()
    if(input_storage==0)then
      if(rank==1)then
        call workflow%fit(xd,y(:,1),used_weights)
      else
        call workflow%fit(xd,y,used_weights)
      end if
    else
      if(rank==1)then
        call workflow%fit(x,y(:,1),used_weights)
      else
        call workflow%fit(x,y,used_weights)
      end if
    end if
  end subroutine
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    write(*,'(*(i0,1x))')shape(a)
    write(*,'(*(es25.17e3,1x))')reshape(transpose(a),[size(a)])
  end subroutine
end program
