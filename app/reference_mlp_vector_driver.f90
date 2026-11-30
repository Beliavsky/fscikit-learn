program reference_mlp_vector_driver
 use sklearn,only:dp,mlp_classifier,mlp_regressor,pipeline,standard_scaler,pca,parameter_set,param, &
  grid_search_cv,randomized_search_cv,cross_validate,cross_val_score,cross_val_predict,cross_validation_options, &
  cross_validation_result,learning_curve,learning_curve_options,learning_curve_result,validation_curve, &
  validation_curve_result,permutation_test_score,permutation_score_result
 use sklearn_common,only:require
 use sklearn_search_adapters,only:fit_search_native,set_search_params,search_classifier,native_scorer_score
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 class(*),allocatable::model
 type(mlp_classifier)::classifier
 type(mlp_regressor)::regressor
 type(pipeline)::graph,inner
 type(standard_scaler)::scaler
 type(pca)::projection
 type(parameter_set)::controls
 type(cross_validation_options)::options
 type(cross_validation_result)::cv
 type(learning_curve_options)::learn_options
 type(learning_curve_result)::learning
 type(validation_curve_result)::curve
 type(permutation_score_result)::permutation
 type(grid_search_cv)::search
 type(randomized_search_cv)::random
 integer::task,prefix,n,p,warm,weighted,incremental,ncontrols,i,j,kind,np
 character(32)::op,method
 character(64)::metric,name,pname
 real(dp),allocatable::x(:,:),y(:),w(:),row(:),prediction(:,:)
 integer,allocatable::labels(:)
 read(*,*)op,method
 read(*,*)task,prefix,n,p,warm,weighted,incremental,ncontrols
 allocate(x(n,p));do i=1,n
  call read_bits(row,p);x(i,:)=row
 end do
 call read_bits(y,n);if(weighted/=0)call read_bits(w,n)
 read(*,*)metric;options%cv=3;options%scoring=metric;options%return_train_score=.true.
 classifier%hidden_layer_sizes=[3];classifier%activation='tanh';classifier%solver='sgd';classifier%random_state=42
 classifier%max_iter=4;classifier%batch_size=7;classifier%shuffle=.false.;classifier%alpha=.01_dp
 classifier%learning_rate_init=.02_dp;classifier%tol=1.e-8_dp;classifier%n_iter_no_change=100;classifier%momentum=.4_dp
 classifier%warm_start=warm/=0
 regressor%hidden_layer_sizes=[3];regressor%activation='tanh';regressor%solver='sgd';regressor%random_state=42
 regressor%max_iter=4;regressor%batch_size=7;regressor%shuffle=.false.;regressor%alpha=.01_dp
 regressor%learning_rate_init=.02_dp;regressor%tol=1.e-8_dp;regressor%n_iter_no_change=100;regressor%momentum=.4_dp
 regressor%warm_start=warm/=0
 if(task==0)then
  labels=int(y);allocate(model,source=classifier)
 else
  allocate(model,source=regressor)
 end if
 if(prefix>=0)then
  np=1;if(prefix==1.or.prefix==3)np=2
  if(prefix==2)np=3
  allocate(graph%steps(np));graph%steps(np)%name='model';allocate(graph%steps(np)%model,source=model)
  if(np>1)then
   graph%steps(1)%name='scale';allocate(graph%steps(1)%model,source=scaler)
  end if
  if(prefix==2)then
   projection%n_components=2;graph%steps(2)%name='pca';allocate(graph%steps(2)%model,source=projection)
  end if
  if(prefix==3)then
   inner=graph;deallocate(graph%steps);allocate(graph%steps(2))
   graph%steps(1)%name='skip';graph%steps(1)%action='passthrough'
   graph%steps(2)%name='nested';allocate(graph%steps(2)%model,source=inner)
  end if
  deallocate(model);allocate(model,source=graph)
 end if
 allocate(controls%items(1))
 do i=1,ncontrols
  read(*,*)name,kind;controls%items(1)%name=trim(name)
  select case(kind)
  case(4);read(*,*)name;controls%items(1)%value=param(trim(name))
  case(5);controls%items(1)%value=param()
  case default
   call read_bits(row,1)
   select case(kind)
   case(1);controls%items(1)%value=param(row(1))
   case(2);controls%items(1)%value=param(int(row(1)))
   case(3);controls%items(1)%value=param(row(1)/=0)
   end select
  end select
  call set_search_params(model,controls)
 end do
 if(warm/=0)call fit_model()
 select case(op)
 case('direct')
  call fit_model()
  if(task==0)then
   call numbers([native_scorer_score(model,x,metric,yi=labels)])
  else
   call numbers([native_scorer_score(model,x,metric,yr=y)])
  end if
 case('validate')
  options%return_indices=.true.
  if(task==0)then
   cv=cross_validate(model,x,labels,options,w)
  else
   cv=cross_validate(model,x,y,options,w)
  end if
  do i=1,3
   call numbers(real(cv%indices(i)%train-1,dp));call numbers(real(cv%indices(i)%test-1,dp))
  end do
  call numbers(cv%test_score(:,1));call numbers(cv%train_score(:,1))
 case('score')
  if(task==0)then
   row=cross_val_score(model,x,labels,options,w)
  else
   row=cross_val_score(model,x,y,options,w)
  end if
  call numbers(row)
 case('predict')
  options%method=method
  if(task==0)then
   prediction=cross_val_predict(model,x,labels,options,w)
  else
   prediction=cross_val_predict(model,x,y,options,w)
  end if
  do i=1,n
   call numbers(prediction(i,:))
  end do
 case('learning')
  learn_options%cross_validation_options=options;learn_options%train_sizes=[.5_dp,1._dp]
  learn_options%exploit_incremental_learning=incremental/=0
  if(task==0)then
   learning=learning_curve(model,x,labels,learn_options,w)
  else
   learning=learning_curve(model,x,y,learn_options,w)
  end if
  call numbers(real(learning%train_sizes,dp))
  call numbers(reshape(learning%test_score,[size(learning%test_score)]))
  call numbers(reshape(learning%train_score,[size(learning%train_score)]))
 case('curve')
  pname='alpha';if(prefix>=0)pname='model__alpha'
  if(prefix==3)pname='nested__model__alpha'
  if(task==0)then
   curve=validation_curve(model,x,labels,trim(pname),[param(.001_dp),param(.01_dp),param(.1_dp)],options,w)
  else
   curve=validation_curve(model,x,y,trim(pname),[param(.001_dp),param(.01_dp),param(.1_dp)],options,w)
  end if
  call numbers(reshape(curve%test_score,[size(curve%test_score)]))
  call numbers(reshape(curve%train_score,[size(curve%train_score)]))
 case('permutation')
  if(task==0)then
   permutation=permutation_test_score(model,x,labels,options,3,42,sample_weight=w)
  else
   permutation=permutation_test_score(model,x,y,options,3,42,sample_weight=w)
  end if
  call numbers([permutation%score,permutation%pvalue]);call numbers(permutation%permutation_scores)
 case('grid','random')
  allocate(search%estimator,source=model);allocate(search%param_grid(1))
  allocate(search%param_grid(1)%axes(1));pname='alpha'
  if(prefix>=0)pname='model__alpha'
  if(prefix==3)pname='nested__model__alpha'
  search%param_grid(1)%axes(1)%name=trim(pname)
  search%param_grid(1)%axes(1)%values=[param(.001_dp),param(.01_dp),param(.1_dp)]
  search%cv=3;search%scoring=metric;search%return_train_score=.true.
  if(op=='random')then
   random%grid_search_cv=search;random%n_iter=2;random%random_state=42
   if(task==0)then
    call random%fit(x,labels,w)
   else
    call random%fit(x,y,w)
   end if
   search=random%grid_search_cv
  else
   if(task==0)then
    call search%fit(x,labels,w)
   else
    call search%fit(x,y,w)
   end if
  end if
  call numbers(search%cv_results_%mean_test_score(:,1));call numbers(search%cv_results_%mean_train_score(:,1))
  call numbers(real(search%cv_results_%rank_test_score(:,1),dp));call numbers([real(search%best_index_-1,dp),search%best_score_])
 case default;call require(.false.,'unknown MLP vector operation')
 end select
contains
 subroutine fit_model()
  if(task==0)then
   call fit_search_native(model,x,yi=labels,sample_weight=w)
  else
   call fit_search_native(model,x,yr=y,sample_weight=w)
  end if
 end subroutine
 subroutine read_bits(values,count)
  real(dp),allocatable,intent(out)::values(:)
  integer,intent(in)::count
  integer(int64)::raw(count)
  read(*,*)raw;values=transfer(raw,[(0._dp,j=1,count)])
 end subroutine
 subroutine numbers(values)
  real(dp),intent(in)::values(:)
  write(*,'(*(es26.17e3,1x))')values
 end subroutine
end program
