program reference_theil_search
 use sklearn_common,only:dp
 use sklearn_linear_model,only:theil_sen_regressor
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_search,only:grid_search_cv,param,parameter_set
 use sklearn_search_adapters,only:set_search_params,fit_search_native
 implicit none
 type(theil_sen_regressor)::leaf
 type(pipeline)::inner,outer
 type(standard_scaler)::scaler
 type(grid_search_cv)::search
 type(parameter_set)::params
 real(dp),allocatable::x(:,:),y(:),q(:,:),pred(:)
 integer::n,p,i,u,v,kind,axis,prefit,seed,intercept,sub,cap,iterations,scoring
 real(dp)::tol
 character(512)::file
 character(:),allocatable::prefix,name
 character(20),parameter::names(6)=[character(20)::'fit_intercept','n_subsamples','max_subpopulation','max_iter','tol','random_state']
 call get_command_argument(1,file);open(newunit=u,file=trim(file),status='old')
 call get_command_argument(2,file);open(newunit=v,file=trim(file),status='replace')
 read(u,*)n,p,kind,axis,prefit,seed,intercept,sub,cap,iterations,tol,scoring
 allocate(x(n,p),y(n),q(7,p))
 do i=1,n
  read(u,*)x(i,:),y(i)
 enddo
 do i=1,7
  read(u,*)q(i,:)
 enddo
 close(u)
 leaf%random_state=seed;leaf%fit_intercept=intercept==1;leaf%n_subsamples=sub
 leaf%max_subpopulation=cap;leaf%max_iter=iterations;leaf%tol=tol
 prefix=''
 if(kind==0)then
  allocate(search%estimator,source=leaf)
 else
  allocate(inner%steps(2));inner%steps(1)%name='scale';inner%steps(2)%name='model'
  allocate(inner%steps(1)%model,source=scaler);allocate(inner%steps(2)%model,source=leaf)
  prefix='model__'
  if(kind==1)then
   allocate(search%estimator,source=inner)
  else
   allocate(outer%steps(2));outer%steps(1)%name='scale';outer%steps(2)%name='inner'
   allocate(outer%steps(1)%model,source=scaler);allocate(outer%steps(2)%model,source=inner)
   allocate(search%estimator,source=outer);prefix='inner__model__'
  endif
 endif
 ! Set every supported control through root/nested typed parameter dispatch.
 allocate(params%items(6))
 do i=1,6
  params%items(i)%name=prefix//trim(names(i))
 enddo
 params%items(1)%value=param(intercept==1);params%items(2)%value=param()
 if(sub>0)params%items(2)%value=param(sub)
 params%items(3)%value=param(cap);params%items(4)%value=param(iterations)
 params%items(5)%value=param(tol);params%items(6)%value=param(seed)
 call set_search_params(search%estimator,params)
 if(prefit==1)call fit_search_native(search%estimator,x,yr=y)
 allocate(search%param_grid(1));allocate(search%param_grid(1)%axes(1))
 name=prefix//trim(names(axis));search%param_grid(1)%axes(1)%name=name
 select case(axis)
 case(1);search%param_grid(1)%axes(1)%values=[param(.false.),param(.true.)]
 case(2);search%param_grid(1)%axes(1)%values=[param(),param(p+2)]
 case(3);search%param_grid(1)%axes(1)%values=[param(7),param(19)]
 case(4);search%param_grid(1)%axes(1)%values=[param(1),param(300)]
 case(5);search%param_grid(1)%axes(1)%values=[param(1.e-2_dp),param(1.e-7_dp)]
 case(6);search%param_grid(1)%axes(1)%values=[param(0),param(42)]
 end select
 search%cv=3;search%return_train_score=.true.
 if(scoring==1)search%scoring='neg_mean_squared_error'
 call search%fit(x,y);pred=search%predict(q)
 write(v,*)search%best_index_,search%n_splits_
 write(v,*)search%best_score_
 write(v,*)search%cv_results_%split_test_score
 write(v,*)search%cv_results_%mean_test_score
 write(v,*)search%cv_results_%std_test_score
 write(v,*)search%cv_results_%rank_test_score
 write(v,*)search%cv_results_%split_train_score
 write(v,*)pred
 write(v,*)search%score(x,y)
 call output_model(search%best_estimator_)
 close(v)
contains
 recursive subroutine output_model(model)
  class(*),intent(in)::model
  select type(model)
  type is(pipeline);call output_model(model%steps(size(model%steps))%model)
  type is(theil_sen_regressor)
   write(v,*)model%n_features_in_,model%n_subsamples_,model%n_subpopulation_,model%n_iter_,merge(1,0,model%exhaustive_)
   write(v,*)model%coef_,model%intercept_,model%breakdown_
   write(v,*)model%max_iter,model%max_subpopulation,model%n_subsamples,model%random_state,merge(1,0,model%fit_intercept)
   write(v,*)model%tol
  end select
 end subroutine
end program
