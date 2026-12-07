program reference_svr_composition_driver
  use sklearn_common,only:dp
  use sklearn_svm,only:svr,nu_svr,linear_svr
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_pipeline,only:pipeline
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(transformed_target_regressor),target::target_model
  type(pipeline),target::workflow
  class(*),allocatable::prototype
  class(*),pointer::leaf
  type(svr)::epsilon_model
  type(nu_svr)::nu_model
  type(linear_svr)::linear_model
  type(standard_scaler)::scale
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),y(:,:),weights(:),used_weights(:),data(:),raw(:,:),pred(:,:),train(:,:),coef(:,:),bias(:)
  integer,allocatable::ptr(:),col(:),support(:)
  real(dp)::scores(2),tolerance
  integer::n,p,m,k,nz,nq,kind,trans,rank,weighted,input_storage,query_storage,graph,positive,intercept,kernel,max_iter,variant,ios
  real(dp)::parameters(2)
  do
    read(*,*,iostat=ios)n,p,m,k,nz,nq,kind,trans,rank,weighted,input_storage,query_storage,graph,positive,intercept,kernel,max_iter,variant,tolerance
    if(ios<0)exit
    if(ios/=0)error stop 'invalid composition linear control header'
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(y(n,k),weights(n));read(*,*)y;read(*,*)weights
    if(allocated(used_weights))deallocate(used_weights)
    if(weighted==1)used_weights=weights
    xd=x%to_dense();qd=q%to_dense()
    epsilon_model=svr();nu_model=nu_svr();linear_model=linear_svr()
    epsilon_model%c=1.3_dp;nu_model%c=1.3_dp;linear_model%c=1.3_dp
    epsilon_model%tol=tolerance;nu_model%tol=tolerance;linear_model%tol=tolerance
    epsilon_model%max_iter=max_iter;nu_model%max_iter=max_iter;linear_model%max_iter=max_iter
    epsilon_model%degree=2;nu_model%degree=2;epsilon_model%coef0=.2_dp;nu_model%coef0=.2_dp
    epsilon_model%epsilon=.07_dp;nu_model%nu=.4_dp;linear_model%epsilon=.07_dp
    epsilon_model%shrinking=positive==1;nu_model%shrinking=positive==1
    linear_model%fit_intercept=intercept==1;linear_model%random_state=17
    if(variant==1)then
      linear_model%loss='squared_epsilon_insensitive';linear_model%dual='false'
    end if
    select case(kernel)
    case(0);epsilon_model%kernel='linear';nu_model%kernel='linear'
    case(1);epsilon_model%kernel='rbf';nu_model%kernel='rbf'
    case(2);epsilon_model%kernel='poly';nu_model%kernel='poly'
    case(3);epsilon_model%kernel='precomputed';nu_model%kernel='precomputed'
    end select
    if(variant==1)then
      epsilon_model%gamma_rule='auto';nu_model%gamma_rule='auto'
    end if
    if(allocated(prototype))deallocate(prototype)
    select case(kind)
    case(0);allocate(prototype,source=epsilon_model)
    case(1);allocate(prototype,source=nu_model)
    case(2);allocate(prototype,source=linear_model)
    end select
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
    if(allocated(support))deallocate(support)
    select type(t=>leaf)
    type is(svr)
      support=t%support_-1;coef=reshape(t%dual_coef_,[1,size(t%dual_coef_)]);bias=[t%intercept_];parameters=[t%gamma_,t%epsilon]
      write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,t%n_support_,t%fit_status_
    type is(nu_svr)
      support=t%support_-1;coef=reshape(t%dual_coef_,[1,size(t%dual_coef_)]);bias=[t%intercept_];parameters=[t%gamma_,t%nu]
      write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,t%n_support_,t%fit_status_
    type is(linear_svr)
      allocate(support(0));coef=reshape(t%coef_,[1,size(t%coef_)]);bias=[t%intercept_];parameters=[0._dp,t%epsilon]
      write(*,'(*(i0,1x))')t%n_features_in_,t%n_iter_,0,-1
    end select
    write(*,'(*(i0,1x))')support
    write(*,'(*(es25.17e3,1x))')parameters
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
