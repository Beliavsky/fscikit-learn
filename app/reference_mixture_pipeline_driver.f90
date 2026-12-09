program reference_mixture_pipeline_driver
 use sklearn_common,only:dp,require
 use sklearn_mixture,only:gaussian_mixture,bayesian_gaussian_mixture
 use sklearn_pipeline,only:pipeline
 use sklearn_preprocessing,only:standard_scaler
 use sklearn_decomposition,only:nmf
 use sklearn_feature_composition,only:feature_union,column_transformer,model_unsupervised_score
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_function_transformer,only:function_transformer
 use sklearn_frozen,only:frozen_estimator
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(pipeline)::model
 class(*),allocatable,target::reference
 type(csr_matrix)::sx,sq
 type(composition_matrix)::probe
 real(dp),allocatable::x(:,:),q(:,:),prob(:,:),ll(:),real_labels(:)
 integer,allocatable::training(:),labels(:),train_query(:)
 real(dp)::value,before
 integer::kind,mode,cov,seed,storage,target,operation,ios
 do
  read(*,*,iostat=ios)kind,mode,cov,seed,storage,target,operation
  if(ios<0)exit
  call require(ios==0,'invalid mixture Pipeline request')
  allocate(x(48,3),q(5,3));read(*,*)x;read(*,*)q
  call build(model,kind,mode,cov,seed,x,reference)
  if(allocated(reference))then
   probe%dense=.7_dp*x+.4_dp
   if(mode==7)then
    block
     type(standard_scaler)::s
     s%with_mean=.false.;probe%dense=s%fit_transform(probe%dense)
    end block
   end if
   before=model_unsupervised_score(reference,probe)
  end if
  if(storage==1)then
   sx=csr_from_dense(x);sq=csr_from_dense(q)
   if(operation==0)then
    select case(target)
    case(0);call model%fit(sx)
    case(1);call model%fit(sx,spread(1._dp,1,48))
    case(2);call model%fit(sx,spread(1,1,48))
    case(3);call model%fit(sx,spread(spread(1._dp,1,48),2,2))
    case(4);call model%fit(sx,spread(spread(1,1,48),2,2))
    end select
   else
    select case(target)
    case(0);training=model%fit_predict(sx)
    case(1);training=model%fit_predict(sx,spread(1._dp,1,48))
    case(2);training=model%fit_predict(sx,spread(1,1,48))
    case(3);training=model%fit_predict(sx,spread(spread(1._dp,1,48),2,2))
    case(4);training=model%fit_predict(sx,spread(spread(1,1,48),2,2))
    end select
   end if
  else
   if(operation==0)then
    select case(target)
    case(0);call model%fit(x)
    case(1);call model%fit(x,spread(1._dp,1,48))
    case(2);call model%fit(x,spread(1,1,48))
    case(3);call model%fit(x,spread(spread(1._dp,1,48),2,2))
    case(4);call model%fit(x,spread(spread(1,1,48),2,2))
    end select
   else
    select case(target)
    case(0);training=model%fit_predict(x)
    case(1);training=model%fit_predict(x,spread(1._dp,1,48))
    case(2);training=model%fit_predict(x,spread(1,1,48))
    case(3);training=model%fit_predict(x,spread(spread(1._dp,1,48),2,2))
    case(4);training=model%fit_predict(x,spread(spread(1,1,48),2,2))
    end select
   end if
  end if
  if(allocated(reference))call require(model_unsupervised_score(reference,probe)==before,'Frozen density reference remains unchanged')
  print '(a)','FIT'
  print *,model%n_features_in_,model%bridge_kind(),merge(1,0,allocated(model%classes_)), &
   merge(1,0,model%bridge_supports('fit_predict')),merge(1,0,model%can_transform()), &
   merge(1,0,model%bridge_supports('predict')),merge(1,0,model%bridge_supports('predict_proba')), &
   merge(1,0,model%bridge_supports('score_samples')),merge(1,0,model%can_inverse()), &
   merge(1,0,model%bridge_supports('decision_function')),merge(1,0,model%bridge_supports('predict_log_proba'))
  if(allocated(training))then
   print *,training
  else
   print *
  end if
  if(storage==1)then
   labels=model%predict_class(sq);real_labels=model%predict(sq);train_query=model%predict_class(sx)
   prob=model%predict_proba(sq);ll=model%score_samples(sq)
   select case(target)
   case(0);value=model%score(sq)
   case(1,2);value=model%score(sq,[0._dp])
   case(3,4);value=model%score(sq,reshape([0._dp,0._dp],[1,2]))
   end select
  else
   labels=model%predict_class(q);real_labels=model%predict(q);train_query=model%predict_class(x)
   prob=model%predict_proba(q);ll=model%score_samples(q)
   select case(target)
   case(0);value=model%score(q)
   case(1,2);value=model%score(q,[0._dp])
   case(3,4);value=model%score(q,reshape([0._dp,0._dp],[1,2]))
   end select
  end if
  call require(all(real_labels==real(labels,dp)),'Pipeline typed component predictions agree')
  print *,labels;print *,prob;print *,ll;print *,value;print *,train_query
  if(allocated(reference))deallocate(reference)
  if(allocated(training))deallocate(training)
  deallocate(x,q)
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
