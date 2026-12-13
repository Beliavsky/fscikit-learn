program reference_target_importance_driver
 use sklearn,only:dp,pipeline,transformed_target_regressor,select_from_model,rfe,rfecv,ridge,standard_scaler, &
 csr_matrix,csr_from_dense,csc_from_csr,kfold
 use sklearn_transformer_protocol,only:dense_transformer
 use,intrinsic::iso_c_binding,only:c_double
 implicit none
 interface
  function target_c_log1p(x)bind(C,name='log1p')result(value)
   import c_double
   real(c_double),value::x
   real(c_double)::value
  end function
  function target_c_expm1(x)bind(C,name='expm1')result(value)
   import c_double
   real(c_double),value::x
   real(c_double)::value
  end function
 end interface
 type(transformed_target_regressor)::target
 type(pipeline)::inner,outer
 type(select_from_model)::selection
 class(rfe),allocatable::recursive
 type(ridge)::reg
 type(standard_scaler)::scale,target_scale
 type(kfold)::splitter
 class(*),allocatable::prototype
 type(csr_matrix)::stored,reduced
 real(dp),allocatable::x(:,:),y(:,:),w(:),weights(:),cv_weights(:),z(:,:),before(:,:),after(:,:),importance(:)
 integer::n,p,kind,transform,inside,outside,storage,outputs,rank,weighted,i,input,output
 real(dp)::score
 character(512)::arg,path
 call get_command_argument(1,arg);open(newunit=input,file=trim(arg),status='old')
 read(input,*)n,p,kind,transform,inside,outside,storage,outputs,rank,weighted
 allocate(x(n,p),y(n,outputs),w(n));do i=1,n;read(input,*)x(i,:),y(i,:),w(i);enddo;close(input)
 if(weighted==1)weights=w
 reg%alpha=.7_dp;reg%solver='lsqr';reg%tol=1.e-12_dp;scale%with_mean=.false.
 if(inside==1)then
  allocate(inner%steps(2));inner%steps(1)%name='scale';allocate(inner%steps(1)%model,source=scale)
  inner%steps(2)%name='reg';allocate(inner%steps(2)%model,source=reg)
  allocate(target%regressor,source=inner);path='regressor_.named_steps.reg.coef_'
 else
  allocate(target%regressor,source=reg);path='regressor_.coef_'
 endif
 if(transform==0)then
  allocate(target%transformer,source=target_scale)
 else
  target%func=>log_target;target%inverse_func=>exp_target
 endif
 if(outside==1)then
  allocate(outer%steps(2));outer%steps(1)%name='scale';allocate(outer%steps(1)%model,source=scale)
  outer%steps(2)%name='target';allocate(outer%steps(2)%model,source=target)
  allocate(prototype,source=outer);path='named_steps.target.'//trim(path)
 else
  allocate(prototype,source=target)
 endif
 stored=csr_from_dense(x)
 select type(prototype)
 class is(dense_transformer)
  block
   use sklearn_feature_storage,only:composition_matrix
   use sklearn_response_storage,only:matrix_prediction
   type(composition_matrix)::design
   type(matrix_prediction)::response
   if(storage==0)then
    design%dense=x
   else
    design%sparse=stored
   endif
   call prototype%bridge_fit_regression(design,y,rank==0,weights)
   response=prototype%bridge_response_readonly(design,'predict');before=response%values
  end block
 end select
 if(kind<=1)then
  selection%importance_getter=path;selection%threshold='median';selection%max_features=2;selection%norm_order=-2
  selection%prefit=kind==1
  if(kind==1)then
   if(storage==0)then
    call selection%fit(x(:1,:2),estimator=prototype)
   else if(storage==1)then
    call selection%fit(csr_from_dense(x(:1,:2)),estimator=prototype)
   else
    call selection%fit(csc_from_csr(csr_from_dense(x(:1,:2))),estimator=prototype)
   endif
  else
   select case(storage)
   case(0)
    if(rank==0)then
     call selection%fit(x,y(:,1),prototype,sample_weight=weights)
    else
     call selection%fit(x,y,prototype,sample_weight=weights)
    endif
   case(1)
    if(rank==0)then
     call selection%fit(stored,y(:,1),prototype,sample_weight=weights)
    else
     call selection%fit(stored,y,prototype,sample_weight=weights)
    endif
   case(2)
    if(rank==0)then
     call selection%fit(csc_from_csr(stored),y(:,1),prototype,sample_weight=weights)
    else
     call selection%fit(csc_from_csr(stored),y,prototype,sample_weight=weights)
    endif
   end select
  endif
 else
  if(kind==3)then
   allocate(rfecv::recursive)
   select type(recursive)
   type is(rfecv)
    splitter%n_splits=3;recursive%cv_splits=splitter%split(n);recursive%scoring='r2'
   end select
   if(weighted==1)cv_weights=w
  else
   allocate(rfe::recursive);recursive%n_features_to_select=2
  endif
  recursive%importance_getter=path;recursive%step=.4_dp
  select case(storage)
  case(0)
   if(rank==0)then
    call recursive%fit(x,y(:,1),prototype,sample_weight=weights,cv_sample_weight=cv_weights)
   else
    call recursive%fit(x,y,prototype,sample_weight=weights,cv_sample_weight=cv_weights)
   endif
  case(1)
   if(rank==0)then
    call recursive%fit(stored,y(:,1),prototype,sample_weight=weights,cv_sample_weight=cv_weights)
   else
    call recursive%fit(stored,y,prototype,sample_weight=weights,cv_sample_weight=cv_weights)
   endif
  case(2)
   if(rank==0)then
    call recursive%fit(csc_from_csr(stored),y(:,1),prototype,sample_weight=weights,cv_sample_weight=cv_weights)
   else
    call recursive%fit(csc_from_csr(stored),y,prototype,sample_weight=weights,cv_sample_weight=cv_weights)
   endif
  end select
 endif
 call get_command_argument(2,arg);open(newunit=output,file=trim(arg),status='replace')
 if(kind<=1)then
  call emit('support',real(merge(1,0,selection%get_support()),dp));call emit('importance',selection%feature_importances())
  call emit('threshold',[selection%threshold_value()]);call emit('features',real([count(selection%get_support()),selection%n_features_in_],dp))
  z=selection%transform(x);call emit('dense',reshape(z,[size(z)]));reduced=selection%transform(stored);z=selection%inverse_transform(z)
 else
  call emit('support',real(merge(1,0,recursive%support_),dp));call emit('ranking',real(recursive%ranking_,dp))
  call emit('features',real([recursive%n_features_,recursive%n_features_in_],dp))
  z=recursive%predict_matrix(x);call emit('prediction',reshape(z,[size(z)]))
  if(rank==0)then
   score=recursive%score(x,y(:,1),weights)
  else
   score=recursive%score(x,y,weights)
  endif
  call emit('score',[score]);z=recursive%transform(x);call emit('dense',reshape(z,[size(z)]))
  z=recursive%inverse_transform(z);reduced=recursive%transform(stored)
  select type(recursive)
  type is(rfecv)
   call emit('counts',real(recursive%cv_results_%n_features,dp));call emit('mean',recursive%cv_results_%mean_test_score)
   call emit('std',recursive%cv_results_%std_test_score);call emit('split',reshape(recursive%cv_results_%split_test_score,[size(recursive%cv_results_%split_test_score)]))
  end select
 endif
 call emit('inverse',reshape(z,[size(z)]));z=reduced%to_dense();call emit('sparse',reshape(z,[size(z)]))
 select type(prototype)
 class is(dense_transformer)
  block
   use sklearn_feature_storage,only:composition_matrix
   use sklearn_response_storage,only:matrix_prediction
   type(composition_matrix)::query
   type(matrix_prediction)::response
   if(storage==0)then
    query%dense=x
   else
    query%sparse=stored
   endif
   response=prototype%bridge_response_readonly(query,'predict');after=response%values
  end block
 end select
 call emit('before',reshape(before,[size(before)]));call emit('after',reshape(after,[size(after)]))
 close(output)
 contains
 function log_target(a)result(b)
 real(dp),intent(in)::a(:,:)
 real(dp),allocatable::b(:,:)
 integer::i,j
 allocate(b(size(a,1),size(a,2)))
 do j=1,size(a,2)
 do i=1,size(a,1);b(i,j)=target_c_log1p(a(i,j));enddo
 enddo
 end function
 function exp_target(a)result(b)
 real(dp),intent(in)::a(:,:)
 real(dp),allocatable::b(:,:)
 integer::i,j
 allocate(b(size(a,1),size(a,2)))
 do j=1,size(a,2)
 do i=1,size(a,1);b(i,j)=target_c_expm1(a(i,j));enddo
 enddo
 end function
 subroutine emit(name,values)
 character(*),intent(in)::name
 real(dp),intent(in)::values(:)
 write(output,'(a,*(1x,es25.16e3))')name,values
 end subroutine
end program
