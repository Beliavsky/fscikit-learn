program reference_gp_search_driver
 use sklearn_common,only:dp,require
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 use sklearn_gp_kernels
 use sklearn_search,only:grid_search_cv,randomized_search_cv,param
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 implicit none
 class(grid_search_cv),allocatable::search
 class(*),allocatable::base
 type(gaussian_process_regressor)::reg
 type(gaussian_process_classifier)::clf
 type(pipeline)::pipe
 type(standard_scaler)::scale
 type(gp_kernel)::kernel,fitted
 real(dp),allocatable::x(:,:),q(:,:),y(:),prediction(:),p(:,:),before(:,:),after(:,:)
 integer,allocatable::labels(:)
 integer::u,v,total,id,n,f,m,family,kind,algorithm,scoring,nc,i,j,k
 logical::proba
 character(:),allocatable::prefix
 character(512)::input,output
 ! Preserve this fixture's optimizer configuration.
 clf%optimizer='none'
 reg%optimizer='none'
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');open(newunit=v,file=trim(output),status='replace');read(u,*)total
 do id=1,total
  read(u,*)n,f,m,family,kind,algorithm,scoring
  allocate(x(n,f),q(m,f),y(n),labels(n));read(u,*)x;read(u,*)y;read(u,*)q;labels=nint(y)
  if(algorithm==0)then
   allocate(grid_search_cv::search)
  else
   allocate(randomized_search_cv::search)
   select type(search)
   type is(randomized_search_cv);search%n_iter=4;search%random_state=17
   end select
  endif
  kernel=rbf_covariance(.8_dp,.true.);reg=gaussian_process_regressor(optimizer='none');reg%alpha=.1_dp;clf=gaussian_process_classifier(optimizer='none')
  select case(kind)
  case(1,6);kernel=constant_covariance(1.2_dp)*rbf_covariance(.8_dp)
  case(4);kernel=((rational_quadratic_covariance(.7_dp,.8_dp,.true.,.true.)*periodic_covariance(.9_dp,1.2_dp,.true.,.true.)+ &
   dot_product_covariance(.5_dp,.true.))+white_covariance(.02_dp,.true.))**2
  case(5);kernel=matern_covariance(.8_dp,1.5_dp,.true.)
  end select
  reg%kernel=kernel;clf%kernel=kernel
  if(kind==7)then
   reg%kernel=gp_kernel();reg%amplitude=1.9_dp;reg%length_scale=.6_dp
   clf%kernel=gp_kernel();clf%amplitude=1.9_dp;clf%length_scale=.6_dp
  endif
  if(family==0)then
   call reg%fit(x,y);before=reshape(reg%predict(q),[m,1]);allocate(base,source=reg)
  else
   call clf%fit(x,labels);before=clf%predict_proba(q);allocate(base,source=clf)
  endif
  prefix=''
  if(kind==2)then
   pipe=pipeline();allocate(pipe%steps(2));pipe%steps(1)%name='scale';allocate(pipe%steps(1)%model,source=scale)
   pipe%steps(2)%name='gp';allocate(pipe%steps(2)%model,source=base);allocate(search%estimator,source=pipe);prefix='gp__'
  else
   allocate(search%estimator,source=base)
  endif
  if(kind==4)then
   allocate(search%param_grid(5))
   do j=1,5
    allocate(search%param_grid(j)%axes(1))
   enddo
   search%param_grid(1)%axes(1)%name='kernel__kernel__k1__k1__k1__alpha';search%param_grid(1)%axes(1)%values=[param(.5_dp),param(1.5_dp)]
   search%param_grid(2)%axes(1)%name='kernel__kernel__k1__k1__k2__periodicity';search%param_grid(2)%axes(1)%values=[param(.7_dp),param(1.3_dp)]
   search%param_grid(3)%axes(1)%name='kernel__kernel__k1__k2__sigma_0';search%param_grid(3)%axes(1)%values=[param(.1_dp),param(.8_dp)]
   search%param_grid(4)%axes(1)%name='kernel__kernel__k2__noise_level';search%param_grid(4)%axes(1)%values=[param(.01_dp),param(.1_dp)]
   search%param_grid(5)%axes(1)%name='kernel__exponent';search%param_grid(5)%axes(1)%values=[param(1._dp),param(2._dp)]
  else
   allocate(search%param_grid(1))
   select case(kind)
   case(0,2,7)
    allocate(search%param_grid(1)%axes(3));search%param_grid(1)%axes(1)%name=prefix//'kernel'
    if(kind==0)then
     search%param_grid(1)%axes(1)%values=[param(rbf_covariance(.4_dp,.true.)),param(matern_covariance(.8_dp,1.5_dp,.true.)), &
      param(constant_covariance(1.2_dp,.true.)*rbf_covariance(1.1_dp,.true.)+white_covariance(.03_dp,.true.))]
    else if(kind==2)then
     search%param_grid(1)%axes(1)%values=[param(rbf_covariance(.8_dp,.true.)),param(matern_covariance(.8_dp,1.5_dp,.true.))]
    else
     search%param_grid(1)%axes(1)%values=[param(),param(rbf_covariance(.8_dp,.true.))]
    endif
    if(kind==2)then
     search%param_grid(1)%axes(2)%name=prefix//'kernel__length_scale';search%param_grid(1)%axes(2)%values=[param(.4_dp),param(1.2_dp)]
    else if(family==0)then
     search%param_grid(1)%axes(2)%name='alpha';search%param_grid(1)%axes(2)%values=[param(.01_dp),param(.1_dp)]
    else
     search%param_grid(1)%axes(2)%name='max_iter_predict';search%param_grid(1)%axes(2)%values=[param(3),param(35)]
    endif
    if(family==0)then
     search%param_grid(1)%axes(3)%name=prefix//'normalize_y'
    else
     search%param_grid(1)%axes(3)%name=prefix//'warm_start'
    endif
    search%param_grid(1)%axes(3)%values=[param(.false.),param(.true.)]
   case(1)
    allocate(search%param_grid(1)%axes(2))
    search%param_grid(1)%axes(1)%name='kernel__k1__constant_value';search%param_grid(1)%axes(1)%values=[param(1._dp),param(2._dp)]
    search%param_grid(1)%axes(2)%name='kernel__k2__length_scale';search%param_grid(1)%axes(2)%values=[param(.4_dp),param(1.2_dp)]
   case(3)
    allocate(search%param_grid(1)%axes(4))
    search%param_grid(1)%axes(1)%name='optimizer';search%param_grid(1)%axes(1)%values=[param(),param('fmin_l_bfgs_b')]
    search%param_grid(1)%axes(2)%name='n_restarts_optimizer';search%param_grid(1)%axes(2)%values=[param(0),param(1)]
    if(family==0)then
     search%param_grid(1)%axes(3)%name='n_targets';search%param_grid(1)%axes(3)%values=[param(),param(1)]
     search%param_grid(1)%axes(4)%name='random_state';search%param_grid(1)%axes(4)%values=[param(7),param(17)]
    else
     search%param_grid(1)%axes(3)%name='multi_class';search%param_grid(1)%axes(3)%values=[param('one_vs_rest'),param('one_vs_one')]
     search%param_grid(1)%axes(4)%name='max_iter_predict';search%param_grid(1)%axes(4)%values=[param(3),param(35)]
    endif
   case(5)
    allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='kernel__nu'
    search%param_grid(1)%axes(1)%values=[param(.5_dp),param(1.5_dp),param(2.5_dp)]
   case(6)
    allocate(search%param_grid(1)%axes(1));search%param_grid(1)%axes(1)%name='kernel__k2__length_scale'
    search%param_grid(1)%axes(1)%values=[param([.4_dp,.7_dp,1.1_dp]),param([.8_dp,1.2_dp,.9_dp]),param(.6_dp)]
   end select
  endif
  search%cv=3;search%return_train_score=.true.
  if(scoring==1)then
   search%scoring='neg_mean_squared_error';if(family==1)search%scoring='neg_log_loss'
  endif
  if(family==0)then
   call search%fit(x,y);prediction=search%predict(q);allocate(p(m,0))
  else
   call search%fit(x,labels);prediction=real(search%predict_class(q),dp)
   proba=has_probability(search%best_estimator_)
   if(proba)then
    p=search%predict_proba(q)
   else
    allocate(p(m,0))
   endif
  endif
  after=prototype_response(search%estimator,q)
  fitted=kernel_of(search%best_estimator_);nc=size(search%cv_results_%params)
  write(v,*)id,nc,search%n_splits_,size(p,2)
  write(v,*)search%cv_results_%mean_test_score;write(v,*)search%cv_results_%std_test_score;write(v,*)search%cv_results_%rank_test_score
  write(v,*)search%cv_results_%split_test_score;write(v,*)search%cv_results_%mean_train_score;write(v,*)search%cv_results_%std_train_score
  write(v,*)search%cv_results_%split_train_score;write(v,*)search%best_index_,search%best_score_
  write(v,*)prediction;write(v,*)p;write(v,*)fitted%matrix(q);write(v,*)merge(1,0,all(before==after));write(v,*)search%n_features_in_
  deallocate(search,base,x,q,y,labels,prediction,p,before,after)
 enddo
 close(u);close(v)
contains
 recursive function prototype_response(model,query)result(values)
  class(*),intent(in)::model
  real(dp),intent(in)::query(:,:)
  real(dp),allocatable::values(:,:)
  select type(model)
  type is(gaussian_process_regressor);values=reshape(model%predict(query),[size(query,1),1])
  type is(gaussian_process_classifier);values=model%predict_proba(query)
  type is(pipeline);values=prototype_response(model%steps(2)%model,query)
  end select
 end function
 recursive function kernel_of(model)result(value)
  class(*),intent(in)::model
  type(gp_kernel)::value
  select type(model)
  type is(gaussian_process_regressor);value=model%kernel_
  type is(gaussian_process_classifier);value=model%kernels_(1)
  type is(pipeline);value=kernel_of(model%steps(2)%model)
  end select
 end function
 recursive logical function has_probability(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  type is(gaussian_process_classifier);ok=.not.(model%multi_class=='one_vs_one'.and.model%n_classes_>2)
  type is(pipeline);ok=has_probability(model%steps(2)%model)
  end select
 end function
end program
