program reference_mean_shift_neighbors_driver
 use sklearn_cluster,only:mean_shift,mean_shift_result
 use sklearn_common,only:dp,require
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(mean_shift)::model,copy
 type(mean_shift_result)::functional
 real(dp),allocatable::x(:,:),q(:,:),seeds(:,:),original(:,:)
 integer,allocatable::labels(:),prediction(:)
 integer::n,p,nq,ns,mode,max_iter,all_points,bins,freq,i,u,v
 real(dp)::bandwidth
 character(2048)::input,output
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=12000;allocate(x(n,1))
  do i=1,n
   x(i,1)=real(i,dp)
  end do
  model%bandwidth=.1_dp;model%cluster_all=.false.;call model%fit(x)
  call require(size(model%cluster_centers_,1)==n,'distinct large-input modes')
  call require(all(model%labels_==[(n-i,i=1,n)]),'large-input nearest-center fit labels')
  prediction=model%predict(x(::97,:)+.25_dp)
  call require(all(prediction==[(n-i,i=1,n,97)]),'large-input brute predict ignores cluster_all cutoff')
  print *,'MeanShift 12000 distinct modes without quadratic distance storage: PASS'
  stop
 end if
 call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old');read(u,*)n,p,nq,ns,mode,bandwidth,max_iter,all_points,bins,freq
 allocate(x(n,p),q(nq,p),seeds(ns,p))
 do i=1,n
  read(u,*)x(i,:)
 end do
 do i=1,nq
  read(u,*)q(i,:)
 end do
 do i=1,ns
  read(u,*)seeds(i,:)
 end do
 close(u);original=x
 model%bandwidth=bandwidth;model%max_iter=max_iter;model%cluster_all=all_points==1
 model%bin_seeding=bins==1;model%min_bin_freq=freq
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 if(mode==1)then
  if(ns>0)then
   labels=model%fit_predict(x,seeds)
  else
   labels=model%fit_predict(x)
  end if
 else
  if(ns>0)then
   call model%fit(x,seeds)
  else
   call model%fit(x)
  end if
  labels=model%labels_
 end if
 if(mode==2)then
  if(bandwidth==-1)then
   if(ns>0)then
    functional=mean_shift(x,seeds=seeds,bin_seeding=bins==1,min_bin_freq=freq,cluster_all=all_points==1,max_iter=max_iter)
   else
    functional=mean_shift(x,bin_seeding=bins==1,min_bin_freq=freq,cluster_all=all_points==1,max_iter=max_iter)
   end if
  else
   if(ns>0)then
    functional=mean_shift(x,bandwidth,seeds,bins==1,freq,all_points==1,max_iter)
   else
    functional=mean_shift(x,bandwidth,bin_seeding=bins==1,min_bin_freq=freq,cluster_all=all_points==1,max_iter=max_iter)
   end if
  end if
 else if(mode==3)then
  copy=model;model=copy
  if(ns>0)then
   call model%fit(x,seeds)
  else
   call model%fit(x)
  end if
 end if
 prediction=model%predict(q)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'MeanShift IEEE state')
 call require(all(transfer(x,[0_int64],size(x))==transfer(original,[0_int64],size(x))),'MeanShift input unchanged')
 open(newunit=v,file=trim(output),status='replace')
 write(v,*)'centers',transpose(model%cluster_centers_)
 write(v,*)'labels',model%labels_;write(v,*)'prediction',prediction
 write(v,*)'state',model%n_features_in_,model%n_iter_
 if(mode==2)then
  write(v,*)'functional_centers',transpose(functional%cluster_centers)
  write(v,*)'functional_labels',functional%labels
 end if
 close(v)
end program
