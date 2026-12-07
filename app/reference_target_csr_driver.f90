program reference_target_csr_driver
  use sklearn_common,only:dp
  use sklearn_compose,only:transformed_target_regressor
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_linear_model,only:ridge,elastic_net,lasso,huber_regressor,poisson_regressor
  use sklearn_sgd,only:sgd_regressor
  use sklearn_neighbors,only:kneighbors_regressor,radius_neighbors_regressor
  use sklearn_kernel_ridge,only:kernel_ridge
  use sklearn_dummy,only:dummy_regressor
  use sklearn_neural_network,only:mlp_regressor
  use sklearn_preprocessing,only:standard_scaler,minmax_scaler,maxabs_scaler,robust_scaler,quantile_transformer
  use sklearn_function_transformer,only:function_transformer
  use sklearn_pipeline,only:pipeline
  use sklearn_feature_storage,only:composition_matrix
  use sklearn_sparse_base_dispatch,only:sparse_train_regressor
  use sklearn_base_dispatch,only:train_regressor
  implicit none
  type(transformed_target_regressor),target::model
  type(transformed_target_regressor),pointer::fitted
  type(pipeline),target::workflow
  type(pipeline)::nested
  type(function_transformer)::f
  type(csr_matrix)::x,q
  type(composition_matrix)::prefix
  real(dp),allocatable::xd(:,:),qd(:,:),y(:,:),weights(:),used_weights(:),data(:),raw(:,:),pred(:,:),train(:,:)
  integer,allocatable::ptr(:),col(:)
  real(dp)::scores(2)
  integer::n,p,m,k,nz,nq,base,trans,rank,weighted,input_storage,query_storage,layout,graph,prefit,ios
  do
    read(*,*,iostat=ios)n,p,m,k,nz,nq,base,trans,rank,weighted,input_storage,query_storage,layout,graph,prefit
    if(ios<0)exit
    if(ios/=0)error stop 'invalid target CSR header'
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(ptr(m+1),col(nq),data(nq));read(*,*)ptr;read(*,*)col;read(*,*)data
    q=csr_from_arrays(m,p,ptr,col,data);deallocate(ptr,col,data)
    allocate(y(n,k),weights(n));read(*,*)y;read(*,*)weights
    if(allocated(used_weights))deallocate(used_weights)
    if(weighted==1)used_weights=weights
    xd=x%to_dense();qd=q%to_dense();model=transformed_target_regressor();workflow=pipeline();nested=pipeline()
    call configure()
    if(prefit==1.and.allocated(model%regressor))then
      if(input_storage==0)then
        call train_regressor(model%regressor,xd,2*y(:,1)+1)
      else
        call sparse_train_regressor(model%regressor,x,2*y(:,1)+1)
      end if
    end if
    if(graph==0)then
      if(input_storage==0)then
        if(rank==1)then
          call model%fit(xd,y(:,1),used_weights)
        else
          call model%fit(xd,y,used_weights)
        end if
      else
        if(rank==1)then
          call model%fit(x,y(:,1),used_weights)
        else
          call model%fit(x,y,used_weights)
        end if
      end if
      fitted=>model
    else
      allocate(workflow%steps(2));workflow%steps(1)%name='features';workflow%steps(2)%name='target'
      f=function_transformer();f%check_inverse=.false.
      if(graph==2)then
        f%func=>double_dense;f%func_csr_to_dense=>double_sparse_dense
      else
        f%func_dense_to_csr=>double_dense_sparse;f%func_csr=>double_sparse
      end if
      if(graph==3)then
        allocate(nested%steps(2));nested%steps(1)%name='encode';nested%steps(2)%name='pass'
        allocate(nested%steps(1)%model,source=f);nested%steps(2)%action='passthrough'
        allocate(workflow%steps(1)%model,source=nested)
      else
        allocate(workflow%steps(1)%model,source=f)
      end if
      allocate(workflow%steps(2)%model,source=model)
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
      select type(t=>workflow%steps(2)%model)
      type is(transformed_target_regressor);fitted=>t
      end select
    end if
    if(query_storage==0)then
      if(graph==0)then
        raw=model%transformed_predict(qd);pred=model%predict_matrix(qd);train=model%predict_matrix(xd)
        if(rank==1)then
          scores=[model%score(xd,y(:,1)),model%score(xd,y(:,1),weights)]
        else
          scores=[model%score(xd,y),model%score(xd,y,weights)]
        end if
      else
        prefix=workflow%transform_prefix_mixed(qd);call raw_prediction()
        pred=workflow%predict_matrix(qd);train=workflow%predict_matrix(xd)
        if(rank==1)then
          scores=[workflow%score(xd,y(:,1)),workflow%score(xd,y(:,1),weights)]
        else
          scores=[workflow%score(xd,y),workflow%score(xd,y,weights)]
        end if
      end if
    else
      if(graph==0)then
        raw=model%transformed_predict(q);pred=model%predict_matrix(q);train=model%predict_matrix(x)
        if(rank==1)then
          scores=[model%score(x,y(:,1)),model%score(x,y(:,1),weights)]
        else
          scores=[model%score(x,y),model%score(x,y,weights)]
        end if
      else
        prefix=workflow%transform_prefix_mixed(q);call raw_prediction()
        pred=workflow%predict_matrix(q);train=workflow%predict_matrix(x)
        if(rank==1)then
          scores=[workflow%score(x,y(:,1)),workflow%score(x,y(:,1),weights)]
        else
          scores=[workflow%score(x,y),workflow%score(x,y,weights)]
        end if
      end if
    end if
    write(*,'(*(i0,1x))')fitted%training_dim_,fitted%n_outputs_,fitted%n_transformed_outputs_,fitted%n_features_in_, &
      merge(1,0,fitted%inverse_checked_),merge(1,0,fitted%inverse_consistent_)
    call emit(raw);call emit(pred);call emit(train);write(*,'(*(es25.17e3,1x))')scores
    deallocate(y,weights)
  end do
contains
  subroutine raw_prediction()
    if(prefix%is_sparse())then
      raw=fitted%transformed_predict(prefix%sparse)
    else
      raw=fitted%transformed_predict(prefix%dense)
    end if
  end subroutine
  subroutine configure()
    type(ridge)::r
    type(elastic_net)::en
    type(lasso)::ls
    type(kneighbors_regressor)::knn
    type(radius_neighbors_regressor)::radius
    type(kernel_ridge)::kernel
    type(dummy_regressor)::dummy
    type(sgd_regressor)::sgd
    type(huber_regressor)::huber
    type(poisson_regressor)::poisson
    type(mlp_regressor)::mlp
    type(standard_scaler)::standard
    type(minmax_scaler)::minmax
    type(maxabs_scaler)::maxabs
    type(robust_scaler)::robust
    type(quantile_transformer)::quantile
    type(function_transformer)::functions
    select case(base)
    case(1)
      r%alpha=.2_dp;r%solver='lsqr';r%tol=1.e-10_dp;allocate(model%regressor,source=r)
    case(2)
      en%alpha=.03_dp;en%l1_ratio=.4_dp;en%max_iter=2000;en%tol=1.e-10_dp;en%warm_start=.true.
      allocate(model%regressor,source=en)
    case(3)
      ls%alpha=.03_dp;ls%max_iter=2000;ls%tol=1.e-10_dp;ls%warm_start=.true.;allocate(model%regressor,source=ls)
    case(4)
      knn%n_neighbors=3;knn%weights='distance';allocate(model%regressor,source=knn)
    case(5)
      kernel%alpha=.3_dp;kernel%kernel='linear';allocate(model%regressor,source=kernel)
    case(6)
      allocate(model%regressor,source=dummy)
    case(7)
      sgd%max_iter=5;sgd%tol=-1;sgd%shuffle=.false.;sgd%learning_rate='constant';sgd%eta0=.01_dp
      sgd%random_state=17;sgd%warm_start=.true.;allocate(model%regressor,source=sgd)
    case(8)
      huber%alpha=.1_dp;huber%tol=1.e-7_dp;huber%max_iter=200;huber%warm_start=.true.
      allocate(model%regressor,source=huber)
    case(9)
      poisson%alpha=.1_dp;poisson%tol=1.e-9_dp;poisson%max_iter=300;poisson%warm_start=.true.
      allocate(model%regressor,source=poisson)
    case(10)
      mlp%hidden_layer_sizes=[3];mlp%solver='lbfgs';mlp%random_state=17;mlp%max_iter=50;mlp%max_fun=200
      mlp%tol=1.e-9_dp;mlp%warm_start=.true.;allocate(model%regressor,source=mlp)
    case(11)
      radius%radius=100;radius%weights='distance';allocate(model%regressor,source=radius)
    end select
    select case(trans)
    case(1);allocate(model%transformer,source=standard)
    case(2);minmax%feature_min=-2;minmax%feature_max=3;allocate(model%transformer,source=minmax)
    case(3);allocate(model%transformer,source=maxabs)
    case(4);allocate(model%transformer,source=robust)
    case(5)
      quantile%n_quantiles=5;quantile%subsample=0;allocate(model%transformer,source=quantile)
    case(6);model%func=>logarithm;model%inverse_func=>exponential
    case(7);model%func=>expand;model%inverse_func=>contract
    end select
  end subroutine
  function logarithm(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=log(a)
  end function
  function exponential(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=exp(a)
  end function
  function expand(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=reshape([a,2*a+1],[size(a,1),2*size(a,2)])
  end function
  function contract(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=a(:,:size(a,2)/2)
  end function
  function double_dense(a)result(b)
    real(dp),intent(in)::a(:,:)
    real(dp),allocatable::b(:,:)
    b=2*a
  end function
  function double_sparse_dense(a)result(b)
    type(csr_matrix),intent(in)::a
    real(dp),allocatable::b(:,:)
    b=2*a%to_dense()
  end function
  function double_dense_sparse(a)result(b)
    real(dp),intent(in)::a(:,:)
    type(csr_matrix)::b
    b=csr_from_dense(2*a)
  end function
  function double_sparse(a)result(b)
    type(csr_matrix),intent(in)::a
    type(csr_matrix)::b
    b=a;b%data=2*b%data
  end function
  subroutine emit(a)
    real(dp),intent(in)::a(:,:)
    write(*,'(*(i0,1x))')shape(a)
    write(*,'(*(es25.17e3,1x))')reshape(transpose(a),[size(a)])
  end subroutine
end program
