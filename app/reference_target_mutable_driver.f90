program reference_target_mutable_driver
 use sklearn_common,only:dp,require
 use sklearn_compose,only:transformed_target_regressor
 use sklearn_pipeline,only:pipeline
 use sklearn_frozen,only:frozen_estimator
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_linear_model,only:ridge
 use sklearn_search,only:grid_search_cv
 use sklearn_parameter_space,only:param
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_response_storage,only:matrix_prediction
 use sklearn_transformer_protocol,only:dense_transformer
 use sklearn_sparse,only:csr_from_dense
 use, intrinsic::iso_c_binding,only:c_double
 implicit none
 interface
  function c_log1p(x)bind(C,name='log1p')result(y)
   import c_double
   real(c_double),value::x
   real(c_double)::y
  end function
  function c_expm1(x)bind(C,name='expm1')result(y)
   import c_double
   real(c_double),value::x
   real(c_double)::y
  end function
 end interface
 type(transformed_target_regressor),target::target
 type(transformed_target_regressor)::inner
 type(pipeline),target::base
 type(pipeline),target::container
 type(frozen_estimator),target::frozen
 type(iterative_imputer)::imputer
 type(ridge),target::reg
 type(standard_scaler)::scaler
 type(grid_search_cv)::search
 type(composition_matrix)::query
 real(dp)::x(24,4),y(24),ym(24,2),w(9),score
 real(dp),allocatable::observed(:,:),a(:,:),b(:,:)
 integer::kind,seed,posterior,rank,mode,i,j,k,u
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)kind,seed,posterior,rank,mode;close(u)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.17_dp*i*j)+.03_dp*j
  end do
  y(i)=5+x(i,1)-.7_dp*x(i,2)+x(i,3);ym(i,:)=[y(i),3+x(i,2)+.2_dp*x(i,4)]
  if(mod(i,3)==0)x(i,1)=-99
  if(mod(i,4)==0)x(i,3)=-99
 end do
 observed=reshape(y,[24,1]);if(rank==3)observed=ym
 w=[(1._dp+.1_dp*i,i=1,9)]
 imputer%missing_is_nan=.false.;imputer%missing_values=-99;imputer%max_iter=2;imputer%tol=0
 imputer%sample_posterior=posterior==1;imputer%random_state=seed
 reg%alpha=.5_dp;reg%solver='lsqr';reg%tol=1.e-12_dp
 allocate(base%steps(2));base%steps(1)%name='impute';base%steps(2)%name='reg'
 if(kind==8)then
  scaler%with_mean=.false.;allocate(base%steps(1)%model,source=scaler);scaler%with_mean=.true.
 else
  allocate(base%steps(1)%model,source=imputer)
 end if
 allocate(base%steps(2)%model,source=reg)
 if(kind==2)then
  allocate(inner%regressor,source=base);allocate(inner%transformer,source=scaler)
  allocate(target%regressor,source=inner)
 else if(kind==9.or.kind==10)then
  ! Frozen fitting ignores transformed targets: fit the wrapped model first.
  if(kind==10)then
   if(mode==2)then
    call reg%fit(x,expand_map(observed))
   else if(rank==1)then
    call reg%fit(x,y)
   else
    call reg%fit(x,observed)
   end if
   frozen%estimator=>reg
  else
   if(mode==2)then
    call base%fit(x,expand_map(observed))
   else if(rank==1)then
    call base%fit(x,y)
   else
    call base%fit(x,observed)
   end if
   frozen%estimator=>base
  end if
  allocate(target%regressor,source=frozen)
 else
  allocate(target%regressor,source=base)
 end if
 select case(mode)
 case(0);allocate(target%transformer,source=scaler)
 case(1);target%func=>log_map;target%inverse_func=>exp_map
 case(2);target%func=>expand_map;target%inverse_func=>contract_map
 end select
 if(kind==3.or.kind==7)then
  allocate(container%steps(1));container%steps(1)%name='target';allocate(container%steps(1)%model,source=target)
 else if(kind==5)then
  call fit_target(target);frozen%estimator=>target
  allocate(container%steps(1));container%steps(1)%name='fixed';allocate(container%steps(1)%model,source=frozen)
 end if
 if(kind==6.or.kind==7)then
  if(kind==6)then
   allocate(search%estimator,source=target)
  else
   allocate(search%estimator,source=container)
  end if
  search%cv=3;search%return_train_score=.true.
  allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
  search%param_grid(1)%axes(1)%name='regressor__reg__alpha'
  if(kind==7)search%param_grid(1)%axes(1)%name='target__regressor__reg__alpha'
  search%param_grid(1)%axes(1)%values=[param(.25_dp),param(1._dp)]
  if(mode==0)search%scoring='neg_mean_squared_error'
  if(mode==2)then
   allocate(search%scorers(2));search%scorers(1)%name='first';search%scorers(2)%name='second';search%refit_metric='first'
   search%scorers(1)%scoring='neg_mean_squared_error';search%scorers(2)%scoring='neg_root_mean_squared_error'
  end if
  if(rank==1)then
   call search%fit(x,y)
  else
   call search%fit(x,observed)
  end if
  call metadata(search%best_estimator_)
  do k=1,size(search%cv_results_%mean_test_score,2)
   write(*,'(*(es25.16e3,1x))')search%cv_results_%split_test_score(:,:,k),search%cv_results_%mean_test_score(:,k),search%cv_results_%std_test_score(:,k),real(search%cv_results_%rank_test_score(:,k),dp),search%cv_results_%split_train_score(:,:,k)
  end do
  write(*,'(*(es25.16e3,1x))')real(search%best_index_-1,dp),search%best_score_
  if(rank==1)then
   block
    real(dp),allocatable::v(:)
    v=search%predict_mutable(x(:9,:));a=reshape(v,[9,1]);score=search%score_mutable(x(:9,:),y(:9))
    v=search%predict_mutable(x(:9,:));b=reshape(v,[9,1])
   end block
  else
   a=search%predict_matrix_mutable(x(:9,:));score=search%score_mutable(x(:9,:),observed(:9,:));b=search%predict_matrix_mutable(x(:9,:))
  end if
  write(*,'(*(es25.16e3,1x))')a,score,b
 else
  if(kind==3.or.kind==5)then
   if(rank==1)then
    call container%fit(x,y)
   else
    call container%fit(x,observed)
   end if
  else
   call fit_target(target)
  end if
  if(kind==4)frozen%estimator=>target
  if(kind==8)then
   query%sparse=csr_from_dense(x(:9,:))
  else
   query%dense=x(:9,:)
  end if
  select case(kind)
  case(3,5);call evaluate(container)
  case(4);call evaluate(frozen)
  case default;call evaluate(target)
  end select
 end if
contains
 subroutine fit_target(model)
  type(transformed_target_regressor),intent(inout)::model
  if(kind==8)then
   if(rank==1)then
    call model%fit(csr_from_dense(x),y)
   else
    call model%fit(csr_from_dense(x),observed)
   end if
  else
   if(rank==1)then
    call model%fit(x,y)
   else
    call model%fit(x,observed)
   end if
  end if
 end subroutine
 recursive subroutine metadata(model)
  class(*),intent(in)::model
  select type(model)
  type is(transformed_target_regressor)
   write(*,'(*(i0,1x))')model%training_dim_,model%n_outputs_,model%n_transformed_outputs_,model%n_features_in_
  type is(pipeline);call metadata(model%steps(size(model%steps))%model)
  type is(frozen_estimator);call metadata(model%estimator)
  end select
 end subroutine
 recursive function transformed(model)result(values)
  class(*),intent(inout)::model
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(transformed_target_regressor)
   if(allocated(query%dense))then
    values=model%transformed_predict_mutable(query%dense)
   else
    values=model%transformed_predict_mutable(query%sparse)
   end if
  type is(pipeline);values=transformed(model%steps(size(model%steps))%model)
  type is(frozen_estimator);values=transformed(model%estimator)
  end select
 end function
 subroutine evaluate(model)
  class(*),intent(inout)::model
  type(matrix_prediction)::response
  call metadata(model)
  select type(model)
  type is(transformed_target_regressor)
   response=model%bridge_response_mutable(query,'predict');a=response%values
   if(kind==10)then
    b=model%predict_matrix(x(:9,:))
    call require(all(a==b),'frozen Ridge readonly and mutable target predictions differ')
   end if
   b=transformed(model)
   score=model%bridge_score_mutable(query,observed(:9,:),w,rank==1)
   response=model%bridge_response_mutable(query,'predict')
  class is(dense_transformer)
   response=model%bridge_response_mutable(query,'predict');a=response%values;b=transformed(model)
   score=model%bridge_score_mutable(query,observed(:9,:),w,rank==1)
   response=model%bridge_response_mutable(query,'predict')
  end select
  write(*,'(*(es25.16e3,1x))')a,b,score,response%values
 end subroutine
 function log_map(values)result(output)
  real(dp),intent(in)::values(:,:)
  real(dp),allocatable::output(:,:)
  integer::i,j
  allocate(output(size(values,1),size(values,2)))
  do j=1,size(values,2)
   do i=1,size(values,1)
    output(i,j)=c_log1p(values(i,j))
   end do
  end do
 end function
 function exp_map(values)result(output)
  real(dp),intent(in)::values(:,:)
  real(dp),allocatable::output(:,:)
  integer::i,j
  allocate(output(size(values,1),size(values,2)))
  do j=1,size(values,2)
   do i=1,size(values,1)
    output(i,j)=c_expm1(values(i,j))
   end do
  end do
 end function
 function expand_map(values)result(output)
  real(dp),intent(in)::values(:,:)
  real(dp),allocatable::output(:,:)
  integer::p
  p=size(values,2);allocate(output(size(values,1),p+1));output(:,:p)=values
  output(:,p+1)=product(values,dim=2)**2
 end function
 function contract_map(values)result(output)
  real(dp),intent(in)::values(:,:)
  real(dp),allocatable::output(:,:)
  output=values(:,:max(1,size(values,2)-1))
 end function
end program
