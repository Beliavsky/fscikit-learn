program reference_make_scorer_driver
 use sklearn,only:dp,make_scorer,metric_scorer,metric_response,parameter_set,param,parameter_value, &
  ridge,gaussian_nb,linear_svc,decision_tree_classifier,kneighbors_classifier,dummy_classifier, &
  mlp_classifier,random_forest_classifier,mean_squared_error,cross_validate,cross_validation_options, &
  cross_validation_result,grid_search_cv,randomized_search_cv,learning_curve,learning_curve_options, &
  learning_curve_result,validation_curve,validation_curve_result,permutation_test_score,permutation_score_result
 use sklearn_common,only:require
 use sklearn_matrix_models,only:matrix_model_fit,matrix_model_response
 use sklearn_search_adapters,only:fit_search_native
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 class(*),allocatable::model
 type(metric_scorer)::scorer
 type(parameter_set)::kwargs
 type(ridge)::regressor
 type(gaussian_nb)::normal
 type(linear_svc)::margin
 type(decision_tree_classifier)::tree
 type(kneighbors_classifier)::neighbors
 type(dummy_classifier)::dummy
 type(mlp_classifier)::network
 type(random_forest_classifier)::forest
 type(metric_response)::response
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(grid_search_cv)::search
 type(randomized_search_cv)::random
 type(learning_curve_options)::learning_options
 type(learning_curve_result)::learning
 type(validation_curve_result)::curve
 type(permutation_score_result)::permutation
 real(dp),allocatable::x(:,:),y(:,:),training(:,:),weights(:),row(:)
 integer(int64),allocatable::bits(:)
 character(32)::operation,method,methods(8)
 character(64)::key
 integer::task,n,p,q,weighted,sign,method_count,parameter_count,i,j,k,kind,target_rank,metric_kind
 logical::proba,decision
 real(dp)::value
 read(*,*)operation
 read(*,*)task,n,p,q,weighted,sign,method_count,parameter_count,target_rank,metric_kind
 allocate(x(n,p),y(n,q),training(n,q),weights(n))
 do i=1,n
  call read_bits(row,p);x(i,:)=row
 end do
 do i=1,n
  call read_bits(row,q);training(i,:)=row
 end do
 do i=1,n
  call read_bits(row,q);y(i,:)=row
 end do
 call read_bits(weights,n)
 call require(method_count>=0.and.method_count<=8,'invalid response method count')
 do i=1,method_count
  read(*,*)methods(i)
 end do
 allocate(kwargs%items(parameter_count))
 do i=1,parameter_count
  read(*,*)key,kind;kwargs%items(i)%name=trim(key)
  if(kind==5)then
   kwargs%items(i)%value=param()
  else if(kind==4)then
   read(*,*)key;kwargs%items(i)%value=param(trim(key))
  else
   call read_bits(row,1)
   if(kind==2)then
   kwargs%items(i)%value=param(int(row(1)))
   else if(kind==3)then
    kwargs%items(i)%value=param(row(1)/=0)
   else
   kwargs%items(i)%value=param(row(1))
   end if
  end if
 end do
 select case(task)
 case(0);allocate(model,source=regressor)
 case(1);allocate(model,source=normal)
 case(2);margin%max_iter=1000;allocate(model,source=margin)
 case(3);tree%max_depth=3;allocate(model,source=tree)
 case(4);neighbors%n_neighbors=3;allocate(model,source=neighbors)
 case(5);allocate(model,source=dummy)
 case(6)
  network%hidden_layer_sizes=[4];network%max_iter=5;network%random_state=13;allocate(model,source=network)
 case(7);forest%n_estimators=3;forest%max_depth=2;allocate(model,source=forest)
 case default;call require(.false.,'unknown fixture model')
 end select
 if(task==1.or.task==2)then
  call fit_search_native(model,x,yi=int(training(:,1)))
 else
  call matrix_model_fit(model,x,training)
 end if
 if(operation=='dump')then
  proba=task/=0.and.task/=2;decision=task==2
  write(*,*)merge(1,0,proba),merge(1,0,decision)
  if(task==1)then
   select type(model)
   type is(gaussian_nb)
    response%array_classes=model%classes_
    response%values=reshape(real(model%predict(x),dp),[n,1]);response%vector_response=.true.
   end select
  else if(task==2)then
   select type(model)
   type is(linear_svc)
    response%array_classes=model%classes_
    response%values=reshape(real(model%predict(x),dp),[n,1]);response%vector_response=.true.
   end select
  else
   response=matrix_model_response(model,x,'predict')
  end if
  if(allocated(response%array_classes))then
   write(*,*)1,size(response%array_classes);write(*,*)response%array_classes
  else if(allocated(response%classes))then
   write(*,*)2,size(response%classes)
   do i=1,size(response%classes)
    write(*,*)size(response%classes(i)%values);write(*,*)response%classes(i)%values
   end do
  else
   write(*,*)0,0
  end if
  call dump(response)
  if(proba)then
   if(task==1)then
    select type(model)
    type is(gaussian_nb);response%values=model%predict_proba(x);response%vector_response=.false.
    end select
   else
    response=matrix_model_response(model,x,'predict_proba')
   end if
   call dump(response)
  end if
  if(decision)then
   select type(model)
   type is(linear_svc)
    response%values=model%decision_function(x);response%vector_response=size(response%values,2)==1
   end select
   call dump(response)
  end if
  stop
 end if
 if(operation=='direct_default')then
  scorer=make_scorer(checksum,greater_is_better=sign>0,kwargs=kwargs)
 else if(operation=='direct_scalar')then
  scorer=make_scorer(checksum,response_method=trim(methods(1)),greater_is_better=sign>0,kwargs=kwargs)
 else if(metric_kind==1)then
  scorer=make_scorer(checksum,methods(:method_count),sign>0,kwargs)
 else
  scorer=make_scorer(loss,methods(:method_count),sign>0,kwargs)
 end if
 if(index(operation,'direct')==1)then
  if(weighted==1)then
   value=scorer%score(model,x,y,weights)
  else
   value=scorer%score(model,x,y)
  end if
  write(*,'(*(es26.17e3,1x))')value
  stop
 end if
 options%cv=3;options%return_train_score=.true.;options%metric=scorer
 if(operation=='cv')then
  if(target_rank==1)then
   if(task==0)then
    cv=cross_validate(model,x,training(:,1),options)
   else
    cv=cross_validate(model,x,int(training(:,1)),options)
   end if
  else
   cv=cross_validate(model,x,training,options)
  end if
  call numbers(reshape(cv%test_score,[size(cv%test_score)]))
  call numbers(reshape(cv%train_score,[size(cv%train_score)]))
 else if(operation=='curve')then
  curve=validation_curve(model,x,training,'alpha',[param(.01_dp),param(1._dp),param(10._dp)],options)
  call numbers(reshape(curve%test_score,[size(curve%test_score)]))
  call numbers(reshape(curve%train_score,[size(curve%train_score)]))
 else if(operation=='learning')then
  learning_options%cross_validation_options=options;learning_options%train_sizes=[.5_dp,1._dp]
  learning=learning_curve(model,x,training,learning_options)
  call numbers(reshape(learning%test_score,[size(learning%test_score)]))
  call numbers(reshape(learning%train_score,[size(learning%train_score)]))
 else if(operation=='permutation')then
  if(target_rank==1)then
   if(task==0)then
    permutation=permutation_test_score(model,x,training(:,1),options,3,42)
   else
    permutation=permutation_test_score(model,x,int(training(:,1)),options,3,42)
   end if
  else
   permutation=permutation_test_score(model,x,training,options,3,42)
  end if
  call numbers([permutation%score,permutation%pvalue]);call numbers(permutation%permutation_scores)
 else
  allocate(search%estimator,source=model);allocate(search%param_grid(1))
  allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='alpha'
  search%param_grid(1)%axes(1)%values=[param(.01_dp),param(1._dp),param(10._dp)]
  search%cv=3;search%metric=scorer;search%return_train_score=.true.
  if(operation=='random')then
   random%grid_search_cv=search;random%n_iter=2;random%random_state=42
   call random%fit(x,training);search=random%grid_search_cv
  else
   call search%fit(x,training)
  end if
  call numbers(search%cv_results_%mean_test_score(:,1));call numbers(search%cv_results_%mean_train_score(:,1))
  call numbers(real(search%cv_results_%rank_test_score(:,1),dp));call numbers([real(search%best_index_-1,dp),search%best_score_])
 end if
contains
 subroutine read_bits(values,nvalues)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::nvalues
  integer(int64)::raw(nvalues)
  read(*,*)raw;values=transfer(raw,[(0._dp,j=1,nvalues)])
 end subroutine
 subroutine numbers(values)
  real(dp),intent(in)::values(:)
  write(*,'(*(es26.17e3,1x))')values
 end subroutine
 subroutine dump(r)
  type(metric_response),intent(in)::r
  integer::a,b
  if(allocated(r%outputs))then
   write(*,*)1,size(r%outputs),0
   do a=1,size(r%outputs)
    write(*,*)size(r%outputs(a)%values,2)
    do b=1,n
     call numbers(r%outputs(a)%values(b,:))
    end do
   end do
  else
   write(*,*)0,size(r%values,2),merge(1,0,r%vector_response)
   do a=1,n
    call numbers(r%values(a,:))
   end do
  end if
 end subroutine
 real(dp) function checksum(truth,r,parameters,sample_weight)result(value)
  real(dp),intent(in)::truth(:,:)
  type(metric_response),intent(in)::r
  type(parameter_set),intent(in)::parameters
  real(dp),optional,intent(in)::sample_weight(:)
  type(parameter_value)::item
  integer::a
  value=0
  if(allocated(r%outputs))then
   value=.1_dp
   do a=1,size(r%outputs)
    value=value+array_sum(r%outputs(a)%values,.false.,sample_weight)
   end do
  else
   value=array_sum(r%values,r%vector_response,sample_weight)
  end if
  if(parameters%find('scale')>0)then
   item=parameters%get('scale');value=value*item%as_real()
  end if
  if(parameters%find('offset')>0)then
   item=parameters%get('offset');value=value+item%as_real()
  end if
 end function
 real(dp) function array_sum(values,vector,sample_weight)result(value)
  real(dp),intent(in)::values(:,:)
  logical,intent(in)::vector
  real(dp),optional,intent(in)::sample_weight(:)
  if(present(sample_weight))then
   value=sum(values*spread(sample_weight,2,size(values,2)))
  else
   value=sum(values)
  end if
  value=value+.01_dp*merge(1,2,vector)
  if(.not.vector)value=value+.001_dp*size(values,2)
 end function
 real(dp) function loss(truth,r,parameters,sample_weight)result(value)
  real(dp),intent(in)::truth(:,:)
  type(metric_response),intent(in)::r
  type(parameter_set),intent(in)::parameters
  real(dp),optional,intent(in)::sample_weight(:)
  value=mean_squared_error(truth,r%values,sample_weight=sample_weight)
 end function
end program
