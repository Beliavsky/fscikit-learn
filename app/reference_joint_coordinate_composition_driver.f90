program reference_joint_coordinate_composition_driver
  use sklearn_common,only:dp
  use sklearn_linear_model,only:elastic_net,lasso,elastic_net_cv,lasso_cv
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_preprocessing,only:standard_scaler
  use sklearn_pipeline,only:pipeline
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  type(transformed_target_regressor),target::target_model
  type(pipeline),target::workflow
  class(*),allocatable::prototype
  class(*),pointer::leaf
  type(elastic_net)::enet
  type(lasso)::lasso_model
  type(elastic_net_cv)::enet_cv
  type(lasso_cv)::lasso_cv_model
  type(standard_scaler)::scale
  type(csr_matrix)::x,q
  real(dp),allocatable::xd(:,:),qd(:,:),y(:,:),weights(:),used_weights(:),data(:),raw(:,:),pred(:,:),train(:,:),coef(:,:),bias(:)
  integer,allocatable::ptr(:),col(:),iterations(:)
  real(dp)::scores(2),tolerance
  integer::n,p,m,k,nz,nq,kind,trans,rank,weighted,input_storage,query_storage,graph,positive,intercept,max_iter,ios
  integer::selection,gram,refits,prefit,fit
  real(dp)::selected(2)
  do
    read(*,*,iostat=ios)n,p,m,k,nz,nq,kind,trans,rank,weighted,input_storage,query_storage,graph,positive,intercept,selection,max_iter,gram,refits,prefit,tolerance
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
    if(allocated(prototype))deallocate(prototype)
    select case(kind)
    case(0);allocate(prototype,source=enet)
    case(1);allocate(prototype,source=lasso_model)
    case(2);allocate(prototype,source=enet_cv)
    case(3);allocate(prototype,source=lasso_cv_model)
    end select
    select type(t=>prototype)
    class is(elastic_net)
      t%alpha=.03_dp;t%l1_ratio=.4_dp;t%fit_intercept=intercept==1;t%positive=positive==1
      t%max_iter=max_iter;t%tol=tolerance;t%random_state=17;t%warm_start=.true.
      if(selection==1)t%selection='random'
      if(gram==1)t%precompute_mode='true'
      select type(t)
      class is(elastic_net_cv)
        t%cv=3;t%alphas=[.3_dp,.03_dp,.003_dp]
        if(gram==1)t%precompute='true'
      end select
      if(prefit==1)then
        if(input_storage==0)then
          call t%fit(xd,2*y+1,used_weights)
        else
          call t%fit(x,2*y+1,used_weights)
        end if
      end if
    end select
    target_model=transformed_target_regressor();workflow=pipeline()
    allocate(target_model%regressor,source=prototype)
    if(trans==1)allocate(target_model%transformer,source=scale)
    if(graph==0)then
      do fit=1,refits
        call fit_target()
      end do
      leaf=>target_model%regressor_
    else
      allocate(workflow%steps(1));workflow%steps(1)%name='regression'
      if(graph==1)then
        allocate(workflow%steps(1)%model,source=prototype)
      else
        allocate(workflow%steps(1)%model,source=target_model)
      end if
      do fit=1,refits
        call fit_pipeline()
      end do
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
    selected=[.03_dp,.4_dp]
    if(kind==1.or.kind==3)selected(2)=1
    select type(t=>leaf)
    class is(elastic_net)
      coef=t%coef_matrix_;bias=t%intercepts_;iterations=t%n_iter_per_target_
      write(*,'(*(i0,1x))')t%n_features_in_,t%n_targets_,size(iterations)
      select type(t)
      class is(elastic_net_cv);selected=[t%alpha_,t%l1_ratio_]
      end select
    end select
    write(*,'(*(i0,1x))')iterations
    write(*,'(*(es25.17e3,1x))')selected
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
