program reference_mixture_pipeline_search_driver
 use sklearn_common,only:dp,require
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:nmf
 use sklearn_feature_composition,only:feature_union,column_transformer
 use sklearn_function_transformer,only:function_transformer
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix
 use sklearn_search,only:grid_search_cv,randomized_search_cv,halving_grid_search_cv,halving_random_search_cv,param
 implicit none
 type(pipeline)::model
 class(*),allocatable,target::reference
 class(grid_search_cv),allocatable::search
 real(dp)::x(48,3),q(5,3),value
 real(dp),allocatable::prob(:,:),ll(:),prediction(:)
 integer,allocatable::labels(:)
 integer::kind,mode,cov,seed,family,target,ios,nc
 character(:),allocatable::prefix
 do
  read(*,*,iostat=ios)kind,mode,cov,seed,family,target
  if(ios<0)exit
  call require(ios==0,'invalid mixture Pipeline search request')
  read(*,*)x;read(*,*)q
  call build(model,kind,mode,cov,seed,x,reference)
  select case(family)
  case(0);allocate(grid_search_cv::search)
  case(1);allocate(randomized_search_cv::search)
  case(2);allocate(halving_grid_search_cv::search)
  case(3);allocate(halving_random_search_cv::search)
  end select
  allocate(search%estimator,source=model);allocate(search%param_grid(1))
  if(mode==8)then
   allocate(search%param_grid(1)%axes(0))
  else
   prefix='density__';if(mode==5)prefix='inner__density__'
   allocate(search%param_grid(1)%axes(2))
   search%param_grid(1)%axes(1)%name=prefix//'n_components';search%param_grid(1)%axes(1)%values=[param(1),param(2)]
   search%param_grid(1)%axes(2)%name=prefix//'reg_covar';search%param_grid(1)%axes(2)%values=[param(1.e-3_dp),param(.05_dp)]
  end if
  search%cv=3;search%return_train_score=.true.
  select type(search)
  class is(randomized_search_cv);search%n_iter=3;search%random_state=seed
  class is(halving_grid_search_cv)
   search%factor=2;search%min_resources=16;search%max_resources=48;search%random_state=seed
   select type(search)
   type is(halving_random_search_cv);search%n_candidates=4;if(mode==8)search%n_candidates=1
   end select
  end select
  select case(target)
  case(0);call search%fit(x);value=search%score(q)
  case(1);call search%fit(x,spread(1._dp,1,48));value=search%score(q,[0._dp])
  case(2);call search%fit(x,spread(1,1,48));value=search%score(q,[0])
  end select
  labels=search%predict_class(q);prediction=search%predict(q);prob=search%predict_proba(q);ll=search%score_samples(q)
  call require(all(prediction==real(labels,dp)),'search Pipeline component labels agree')
  call require(.not.allocated(search%classes_),'density search does not fabricate class metadata')
  nc=size(search%cv_results_%params)
  print *,nc,search%best_index_,search%best_score_,value
  print *,search%cv_results_%split_test_score;print *,search%cv_results_%split_train_score
  print *,search%cv_results_%mean_test_score;print *,search%cv_results_%std_test_score
  print *,search%cv_results_%rank_test_score;print *,labels;print *,prob;print *,ll
  select type(search)
  class is(halving_grid_search_cv);print *,search%n_iterations_;print *,search%n_resources_;print *,search%n_candidates_
  class default;print *,0;print *;print *
  end select
  deallocate(search)
  if(allocated(reference))deallocate(reference)
 end do
contains
 recursive subroutine build(chain,kind,mode,cov,seed,x,reference)
  type(pipeline),intent(out)::chain
  integer,intent(in)::kind,mode,cov,seed
  real(dp),intent(in)::x(:,:)
  class(*),allocatable,target,intent(inout)::reference
  class(*),allocatable::density
  type(gaussian_mixture)::g
  type(bayesian_gaussian_mixture)::b
  type(standard_scaler)::s
  type(nmf)::reduce
  type(function_transformer)::decode
  type(feature_union)::u
  type(column_transformer)::c
  type(pipeline)::inner
  type(frozen_estimator)::f
  real(dp),allocatable::z(:,:)
  character(16),parameter::covs(4)=[character(16)::'full','tied','diag','spherical']
  s%with_mean=.false.
  g=gaussian_mixture(n_components=2,max_iter=4,random_state=seed,covariance_type=covs(cov),reg_covar=1.e-3_dp)
  b=bayesian_gaussian_mixture(n_components=2,max_iter=4,random_state=seed,covariance_type=covs(cov),reg_covar=1.e-3_dp)
  if(kind==0)then
   allocate(density,source=g)
  else
   allocate(density,source=b)
  end if
  if(mode==1.or.mode==5.or.mode==8.or.mode==9)then
   allocate(chain%steps(1));chain%steps(1)%name='inner'
   if(mode==1)then
    call build(inner,kind,0,cov,seed,x,reference)
   else if(mode==5)then
    call build(inner,kind,4,cov,seed,x,reference)
   else
    call build(inner,kind,merge(6,0,mode==8),cov,seed,x,reference)
   end if
   if(mode>=8)then
    allocate(reference,source=inner)
    select type(r=>reference)
    type is(pipeline);call r%fit(.7_dp*x+.4_dp)
    end select
    call f%set_params(reference);allocate(chain%steps(1)%model,source=f)
   else
    allocate(chain%steps(1)%model,source=inner)
   end if
   return
  end if
  allocate(chain%steps(2));chain%steps(1)%name='features';chain%steps(2)%name='density'
  select case(mode)
  case(0,7);allocate(chain%steps(1)%model,source=s)
  case(2)
   allocate(u%transformer_list(2));u%transformer_list(1)%name='scaled';allocate(u%transformer_list(1)%model,source=s)
   u%transformer_list(2)%name='raw';u%transformer_list(2)%action='passthrough'
   allocate(chain%steps(1)%model,source=u)
  case(3)
   allocate(c%transformers(1));c%transformers(1)%name='scaled';c%transformers(1)%columns=[3,1]
   allocate(c%transformers(1)%model,source=s);c%remainder%action='passthrough'
   allocate(chain%steps(1)%model,source=c)
  case(4)
   reduce%n_components=2;reduce%solver='cd';reduce%max_iter=1;reduce%tol=0;reduce%init='random';reduce%random_state=seed
   allocate(chain%steps(1)%model,source=reduce)
  case(6)
   decode%validate=.true.;decode%accept_sparse=.true.;decode%func_csr_to_dense=>to_dense
   allocate(chain%steps(1)%model,source=decode)
  end select
  if(mode==7)then
   z=s%fit_transform(.7_dp*x+.4_dp)
   allocate(reference,source=density)
   select type(r=>reference)
   type is(gaussian_mixture);call r%fit(z)
   type is(bayesian_gaussian_mixture);call r%fit(z)
   end select
   call f%set_params(reference);allocate(chain%steps(2)%model,source=f)
  else
   allocate(chain%steps(2)%model,source=density)
  end if
 end subroutine
 function to_dense(input)result(output)
  type(csr_matrix),intent(in)::input
  real(dp),allocatable::output(:,:)
  output=input%to_dense()
 end function
end program
