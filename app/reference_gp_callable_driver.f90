program reference_gp_callable_driver
 use sklearn_common,only:dp
 use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
 use sklearn_gp_kernels,only:gp_kernel,constant_covariance,rbf_covariance,operator(*)
 use sklearn_gp_optimizer_interfaces,only:gp_objective
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_negative_inf
 implicit none
 type(gaussian_process_regressor)::r
 type(gaussian_process_classifier)::c
 type(gp_kernel)::base
 real(dp),allocatable::x(:,:),target(:,:),query(:,:),bounds(:,:),theta(:,:),prediction(:),second(:,:),g(:)
 real(dp),allocatable::starts(:,:),ends(:,:),mins(:),et(:,:),eg(:,:),ev(:),flags(:)
 integer,allocatable::labels(:)
 integer::u,v,ncases,id,n,d,m,family,outputs,k,restarts,seed,warm,limit,mode,which,shape,dim,channels,i,nruns,nevals
 real(dp)::lml
 character(512)::input_path,output_path
 ! Preserve this fixture's optimizer configuration.
 c%optimizer='none'
 r%optimizer='none'
 call get_command_argument(1,input_path);call get_command_argument(2,output_path)
 open(newunit=u,file=trim(input_path),status='old');open(newunit=v,file=trim(output_path),status='replace');read(u,*)ncases
 do id=1,ncases
  read(u,*)n,d,m,family,outputs,k,restarts,seed,warm,limit,mode,which,shape
  allocate(x(n,d),target(n,outputs),query(m,d),labels(n));read(u,*)x;read(u,*)target;read(u,*)query;read(u,*)labels
  if(which==0)base=constant_covariance(1.1_dp)*rbf_covariance(.8_dp)
  if(which==1)base=constant_covariance(1.1_dp)*rbf_covariance([.8_dp,1.2_dp])
  if(which==2)base=constant_covariance(1.1_dp,.true.)*rbf_covariance(.8_dp,.true.)
  dim=base%n_dims();bounds=spread([log(.5_dp),log(1.5_dp)],1,dim);base=base%with_bounds(bounds)
  allocate(starts(64,dim),ends(64,dim),mins(64),et(256,dim),eg(256,dim),ev(256),flags(256))
  starts=0;ends=0;mins=0;et=0;eg=0;ev=0;flags=0;nruns=0;nevals=0
  if(family==0)then
   r=gaussian_process_regressor(optimizer='none');r%kernel=base;r%alpha=.1_dp;r%normalize_y=warm==1
   r%optimizer='callable';r%optimizer_function=>optimize;r%n_restarts_optimizer=restarts;r%random_state=seed
   if(outputs==1)then
    call r%fit(x,target(:,1));prediction=r%predict(query);second=reshape(r%predict_std(query),[m,1])
   else
    call r%fit(x,target);prediction=reshape(r%predict_multi(query),[m*outputs]);second=r%predict_std_multi(query)
   end if
   theta=reshape(r%kernel_%theta(),[1,dim]);channels=1;lml=r%log_marginal_likelihood_
  else
   c=gaussian_process_classifier(optimizer='none');c%kernel=base;c%optimizer='callable';c%optimizer_function=>optimize
   c%n_restarts_optimizer=restarts;c%random_state=seed;c%warm_start=warm==1;c%max_iter_predict=limit
   if(shape==1)c%multi_class='one_vs_one'
   call c%fit(x,labels);prediction=real(c%predict(query),dp)
   if(shape==0.or.k==2)then
    second=c%predict_proba(query)
   else
    second=spread(spread(0._dp,1,m),2,k)
   end if
   channels=size(c%kernels_);allocate(theta(channels,dim))
   do i=1,channels;theta(i,:)=c%kernels_(i)%theta();end do
   lml=c%log_marginal_likelihood_
  end if
  write(v,*)id,dim,channels,nruns,nevals,size(prediction),size(second,2)
  write(v,*)theta;write(v,*)lml;write(v,*)prediction;write(v,*)second
  write(v,*)starts(:nruns,:);write(v,*)ends(:nruns,:);write(v,*)mins(:nruns)
  write(v,*)et(:nevals,:);write(v,*)ev(:nevals);write(v,*)eg(:nevals,:);write(v,*)flags(:nevals)
  deallocate(x,target,query,labels,theta,starts,ends,mins,et,eg,ev,flags,prediction,second)
 end do
 close(u);close(v)
contains
 subroutine evaluate(objective,point,gradient_requested,value,gradient)
  procedure(gp_objective)::objective
  real(dp),intent(in)::point(:)
  logical,intent(in)::gradient_requested
  real(dp),intent(out)::value
  real(dp),allocatable,intent(out)::gradient(:)
  if(gradient_requested)then
   call objective(point,value,gradient)
  else
   call objective(point,value);gradient=spread(0._dp,1,size(point))
  end if
  nevals=nevals+1;et(nevals,:)=point;ev(nevals)=value;eg(nevals,:)=gradient;flags(nevals)=merge(1._dp,0._dp,gradient_requested)
 end subroutine
 subroutine optimize(objective,initial,bounds,point,minimum)
  procedure(gp_objective)::objective
  real(dp),intent(in)::initial(:),bounds(:,:)
  real(dp),allocatable,intent(out)::point(:)
  real(dp),intent(out)::minimum
  real(dp),allocatable::gradient(:)
  real(dp)::first,second_value
  nruns=nruns+1;starts(nruns,:)=initial;point=initial
  select case(mode)
  case(0);call evaluate(objective,point,.false.,minimum,gradient)
  case(1)
   call evaluate(objective,point,.true.,first,gradient)
   call evaluate(objective,point,.false.,minimum,gradient)
  case(2)
   call evaluate(objective,point,.true.,first,gradient)
   point=max(bounds(:,1),min(bounds(:,2),point-.02_dp*gradient/max(1._dp,sqrt(sum(gradient**2)))))
   call evaluate(objective,point,.false.,minimum,gradient)
  case(3);minimum=10+real(nruns,dp)
  case(4);point=point+.1_dp;minimum=-real(nruns,dp)
  case(5)
   call evaluate(objective,point,.false.,minimum,gradient)
   if(restarts==0.or.mod(nruns-1,restarts+1)==1)minimum=ieee_value(0._dp,ieee_quiet_nan)
  case(6)
   call evaluate(objective,point,.false.,minimum,gradient);minimum=ieee_value(0._dp,ieee_positive_inf)
  case(7)
   call evaluate(objective,point,.false.,minimum,gradient);minimum=ieee_value(0._dp,ieee_negative_inf)
  end select
  ends(nruns,:)=point;mins(nruns)=minimum
 end subroutine
end program
