program reference_gp_restart_order
  use sklearn_common,only:dp,require
  use sklearn_gaussian_process,only:gaussian_process_regressor,gaussian_process_classifier
  use sklearn_gp_kernels
  use sklearn_gp_optimizer_interfaces,only:gp_objective
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf,ieee_negative_inf
  implicit none
  type(gaussian_process_regressor)::reg
  type(gaussian_process_classifier)::cls
  type(gp_kernel)::kernel
  type(legacy_random_state),target::rng,other
  type(legacy_random_state),pointer::chosen
  real(dp)::x(12,2),y(12,3),limits(2,2),warm
  integer::input,output,family,targets,matrix,bounds,restarts,cache,selected,consume,evaluate,fixed,opt,i,calls=0
  integer::labels(12),values(4)=[-7,11,23,41]
  integer(int64)::seed
  character(1024)::path
  character(30)::prefix
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)family,targets,matrix,bounds,restarts,seed,cache,selected,consume,evaluate,fixed,opt
  call seed_legacy_uint32(rng,seed);call other%seed(123);if(cache/=0)warm=rng%normal()
  chosen=>null();if(selected==1)chosen=>rng
  if(selected==2)chosen=>other
  do i=1,12
    x(i,1)=real(i-6,dp)/5;x(i,2)=cos(x(i,1))
  end do
  y(:,1)=sin(1.3_dp*x(:,1))+2;y(:,2)=4*cos(.7_dp*x(:,1))-3;y(:,3)=5
  labels=[(values(mod(i-1,min(targets,4))+1),i=1,12)]
  kernel=constant_covariance(1.2_dp,fixed/=0)*rbf_covariance(.8_dp,fixed/=0)
  if(fixed==0)then
    limits(:,1)=log(.1_dp);limits(:,2)=log(2._dp)
    if(bounds==1.or.bounds==3)limits(:,2)=ieee_value(0._dp,ieee_positive_inf)
    if(bounds==2.or.bounds==3)limits(:,1)=ieee_value(0._dp,ieee_negative_inf)
    kernel=kernel%with_bounds(limits)
  end if
  reg%kernel=kernel;reg%n_restarts_optimizer=restarts;reg%alpha=.04_dp;reg%n_targets=targets
  cls%kernel=kernel;cls%n_restarts_optimizer=restarts
  if(targets==4)cls%multi_class='one_vs_one'
  reg%random_state=7;cls%random_state=7
  if(selected/=0)then
    reg%random_state=-1;cls%random_state=-1
  end if
  if(opt==0)then
    reg%optimizer='none';cls%optimizer='none'
  else if(opt==1)then
    reg%optimizer='callable';reg%optimizer_function=>optimizer
    cls%optimizer='callable';cls%optimizer_function=>optimizer
  end if
  if(family==0)then
    if(targets==1.and.matrix==0)then
      call reg%fit(x,y(:,1),random_state=chosen)
    else
      call reg%fit(x,y(:,:targets),random_state=chosen)
    end if
  else
    call cls%fit(x,labels,random_state=chosen)
  end if
  prefix='final_';call snapshot();call vector('calls',[real(calls,dp)]);flush(output)
  close(output);close(input)
contains
  subroutine optimizer(objective,initial_theta,limits,theta_opt,minimum)
    procedure(gp_objective)::objective
    real(dp),intent(in)::initial_theta(:),limits(:,:)
    real(dp),allocatable,intent(out)::theta_opt(:)
    real(dp),intent(out)::minimum
    real(dp)::draw(3)
    calls=calls+1;write(prefix,'(a,i0,a)')'c',calls,'_';draw=0
    if(consume/=0)then
      draw(1)=rng%normal();draw(2)=rng%uniform();draw(3)=real(rng%raw_uint32(),dp)
    end if
    theta_opt=initial_theta;minimum=-17
    if(evaluate/=0)call objective(theta_opt,minimum)
    call vector('initial',initial_theta);call vector('draw',draw);call vector('value',[minimum])
    call snapshot();flush(output)
  end subroutine
  subroutine snapshot()
    type(legacy_random_state)::a,b
    real(dp)::v(3)
    integer::j
    a=rng;b=other
    do j=1,5
      v(1)=a%normal();v(2)=a%uniform();v(3)=real(a%raw_uint32(),dp);call vector('rng'//achar(48+j),v)
      v(1)=b%normal();v(2)=b%uniform();v(3)=real(b%raw_uint32(),dp);call vector('other'//achar(48+j),v)
    end do
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(output,'(a,1x,*(es25.16e3,1x))')trim(prefix)//name,a
  end subroutine
end program
