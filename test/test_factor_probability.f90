program test_factor_probability
 use sklearn_common,only:dp,require
 use sklearn_factor_analysis,only:factor_analysis
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(factor_analysis)::model
 real(dp),allocatable::value(:,:),x(:,:),components(:,:),noise(:),mean(:)
 logical::flags(size(ieee_all)),halting(size(ieee_all)),now_flags(size(ieee_all)),now_halting(size(ieee_all))
 integer::u,v,n,p,k,ctor,method,c
 character(1024)::arg
 real(dp)::guard_x(1,1)
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  model%n_components=0;model%components_=reshape([1._dp,2._dp],[1,2]);model%noise_variance_=[2._dp,-4._dp]
  model%mean_=[0._dp,0._dp];value=model%get_precision()
  call require(value(1,1)==.5_dp.and.value(2,2)==-.25_dp.and.value(1,2)==0,'FA constructor zero precision')
  print *,'factor probability native passed';stop
 end if
 if(trim(arg)=='unfitted')then
  call get_command_argument(2,arg);read(arg,*)method;guard_x=0
  select case(method)
  case(0);value=model%get_covariance()
  case(1);value=model%get_precision()
  case(2);value=model%transform(guard_x)
  case(3);value=reshape(model%score_samples(guard_x),[1,1])
  case(4);value=reshape([model%score(guard_x)],[1,1])
  end select
  error stop 'unfitted accepted'
 end if
 open(newunit=u,file=trim(arg),status='old');call get_command_argument(2,arg)
 open(newunit=v,file=trim(arg),status='replace');read(u,*)n
 do c=1,n
  model=factor_analysis();read(u,*)p,k,ctor,method
  if(allocated(x))deallocate(x)
  allocate(model%components_(k,p),model%noise_variance_(p),model%mean_(p),x(3,p))
  read(u,*)model%components_;read(u,*)model%noise_variance_;read(u,*)model%mean_;read(u,*)x
  model%n_components=ctor;components=model%components_;noise=model%noise_variance_;mean=model%mean_
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,halting)
  select case(method)
  case(0);value=model%get_covariance()
  case(1);value=model%get_precision()
  case(2);value=model%transform(x)
  case(3);value=reshape(model%score_samples(x),[3,1])
  case(4);value=reshape([model%score(x)],[1,1])
  end select
  call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_halting)
  call require(all(flags.eqv.now_flags).and.all(halting.eqv.now_halting),'FA generative IEEE state')
  call require(all(transfer(components,[0_int64],size(components))==transfer(model%components_,[0_int64],size(components))),'FA components preserved')
  call require(all(transfer(noise,[0_int64],size(noise))==transfer(model%noise_variance_,[0_int64],size(noise))),'FA noise preserved')
  call require(all(transfer(mean,[0_int64],size(mean))==transfer(model%mean_,[0_int64],size(mean))),'FA mean preserved')
  write(v,*)c,size(value,1),size(value,2);write(v,*)value
 end do
 close(u);close(v)
end program
