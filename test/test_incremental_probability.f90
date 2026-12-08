program test_incremental_probability
 use sklearn_common,only:dp,require
 use sklearn_incremental_pca,only:incremental_pca
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(incremental_pca)::model
 real(dp),allocatable::values(:,:),components(:,:),variance(:)
 logical::flags(size(ieee_all)),halting(size(ieee_all)),now_flags(size(ieee_all)),now_halting(size(ieee_all))
 real(dp)::noise
 integer::u,v,n,p,k,w,method,c
 character(1024)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  model%n_components_=2;model%components_=reshape([1._dp,0._dp,0._dp,1._dp,0._dp,0._dp],[2,3])
  model%explained_variance_=[5._dp,3._dp];model%noise_variance_=1
  values=model%get_covariance()
  call require(all(abs([values(1,1),values(2,2),values(3,3)]-[5._dp,3._dp,1._dp])<1e-14_dp),'IPCA covariance')
  values=model%get_precision()
  call require(all(abs([values(1,1),values(2,2),values(3,3)]-[.2_dp,1._dp/3,1._dp])<1e-14_dp),'IPCA precision')
  model%whiten=.true.;values=model%get_covariance()
  call require(all(abs([values(1,1),values(2,2),values(3,3)]-[21._dp,7._dp,1._dp])<1e-13_dp),'IPCA whitened covariance')
  print *,'incremental probability native passed';stop
 end if
 if(trim(arg)=='unfitted_covariance'.or.trim(arg)=='unfitted_precision')then
  if(trim(arg)=='unfitted_covariance')values=model%get_covariance()
  if(trim(arg)=='unfitted_precision')values=model%get_precision()
  stop
 end if
 open(newunit=u,file=trim(arg),status='old');call get_command_argument(2,arg)
 open(newunit=v,file=trim(arg),status='replace');read(u,*)n
 do c=1,n
  model=incremental_pca();read(u,*)p,k,w,method,model%noise_variance_
  allocate(model%components_(k,p),model%explained_variance_(k))
  read(u,*)model%components_;read(u,*)model%explained_variance_
  model%n_components_=k;model%n_features_in_=p;model%n_samples_seen_=1;model%whiten=w==1
  components=model%components_;variance=model%explained_variance_;noise=model%noise_variance_
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,halting)
  if(method==0)then
   values=model%get_covariance()
  else
   values=model%get_precision()
  end if
  call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_halting)
  call require(all(flags.eqv.now_flags).and.all(halting.eqv.now_halting),'IPCA probability IEEE state')
  call require(all(transfer(components,[0_int64],size(components))== &
    transfer(model%components_,[0_int64],size(components))),'IPCA components preserved')
  call require(all(transfer(variance,[0_int64],size(variance))== &
    transfer(model%explained_variance_,[0_int64],size(variance))),'IPCA variances preserved')
  call require(transfer(noise,0_int64)==transfer(model%noise_variance_,0_int64),'IPCA noise preserved')
  write(v,*)c,p;write(v,*)values
 end do
 close(u);close(v)
end program
