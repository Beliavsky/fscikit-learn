program reference_gpr_streams
  use sklearn_common,only:dp,require
  use sklearn_gaussian_process,only:gaussian_process_regressor
  use sklearn_gp_kernels
  use sklearn_gp_optimizer_interfaces,only:gp_objective
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(gaussian_process_regressor)::model
  type(legacy_random_state),target::rng,other
  type(legacy_random_state),pointer::chosen
  real(dp)::x(9,2),y(9,3),query(5,2),warm,normal,uniform,draw_log(100,2),initial_log(100,3)
  real(dp),allocatable::samples(:,:,:),single(:,:),prediction(:,:),cov(:,:,:),theta(:)
  integer(int64)::seed,bits
  integer::input,output,ops,cache,targets,matrix,code,restarts,opt,norm,k,op,draws,m,selected,i,j,calls
  character(1024)::path
  character(32)::prefix
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)ops,seed,cache,targets,matrix,code,restarts,opt,norm
  call seed_legacy_uint32(rng,seed);call other%seed(123)
  if(cache/=0)warm=rng%normal()
  do i=1,9
    x(i,1)=real(i-5,dp)/4;x(i,2)=cos(x(i,1))
  end do
  y(:,1)=sin(1.3_dp*x(:,1))+2;y(:,2)=4*cos(.7_dp*x(:,1))-3;y(:,3)=5
  do i=1,5
    query(i,1)=real(i-3,dp)/3;query(i,2)=cos(query(i,1))+.03_dp
  end do
  model%n_targets=targets;model%alpha=.04_dp;model%n_restarts_optimizer=restarts;model%normalize_y=norm/=0
  select case(code)
  case(0);model%kernel=constant_covariance(1.2_dp)*rbf_covariance(.8_dp)+white_covariance(.07_dp)
  case(1);model%kernel=constant_covariance(1.2_dp,.true.)*rbf_covariance(.8_dp,.true.)+white_covariance(.07_dp,.true.)
  case(2);model%kernel=white_covariance(.2_dp,.true.)
  case(3);model%kernel=constant_covariance(0._dp,.true.)
  end select
  if(code==0)then
    block
      real(dp)::bounds(3,2)
      bounds(:,1)=log(.05_dp);bounds(:,2)=log(3._dp);model%kernel=model%kernel%with_bounds(bounds)
    end block
  end if
  select case(opt)
  case(0);model%optimizer='none'
  case(1,3);model%optimizer='callable';model%optimizer_function=>optimizer
  case(2);model%optimizer='fmin_l_bfgs_b'
  end select
  do k=1,ops
    read(input,*)op,draws,m,selected
    chosen=>null();if(selected==1)chosen=>rng
    if(selected==2)chosen=>other
    model%random_state=7;if(selected/=0)model%random_state=-1
    write(prefix,'(i0,a)')k,'_';calls=0;draw_log=0;initial_log=0
    print '(a,i0)','gpr_stage ',k
    select case(op)
    case(1)
      if(matrix==0.and.targets==1)then
        call model%fit(x,y(:,1),random_state=chosen)
      else
        call model%fit(x,y(:,:targets),random_state=chosen)
      end if
      call matrix_out('theta',reshape(model%kernel_%theta(),[1,model%kernel_%n_dims()]))
      call matrix_out('points',model%optimization_points_);call vector('values',model%optimization_values_)
      call vector('likelihood',[model%log_marginal_likelihood_]);call vector('calls',[real(calls,dp)])
      call matrix_out('initial',initial_log(:calls,:));call matrix_out('callback_draws',draw_log(:calls,:))
    case(2)
      if(associated(chosen))then
        samples=model%sample_y_multi(query(:m,:),draws,chosen)
      else
        samples=model%sample_y_multi(query(:m,:),draws,7)
      end if
      call vector('samples',reshape(samples,[size(samples)]))
    case(3)
      if(associated(chosen))then
        single=model%sample_y(query(:m,:),n_samples=draws,random_state=chosen)
      else
        single=model%sample_y(query(:m,:),n_samples=draws,random_state=7)
      end if
      call vector('samples',reshape(single,[size(single)]))
    case(4)
      samples=model%sample_y_multi(query(:m,:),random_state=rng)
      call vector('samples',reshape(samples,[size(samples)]))
    end select
    prediction=model%predict_multi(query(:m,:));cov=model%predict_cov_multi(query(:m,:))
    call matrix_out('mean',prediction);call vector('cov',reshape(cov,[size(cov)]))
    do j=1,3
      normal=rng%normal();uniform=rng%uniform();bits=rng%raw_uint32();call vector('tail'//achar(48+j),[normal,uniform,real(bits,dp)])
      normal=other%normal();uniform=other%uniform();bits=other%raw_uint32();call vector('other'//achar(48+j),[normal,uniform,real(bits,dp)])
    end do
  end do
  close(input);close(output)
contains
  subroutine optimizer(objective,initial_theta,bounds,theta_opt,minimum)
    procedure(gp_objective)::objective
    real(dp),intent(in)::initial_theta(:),bounds(:,:)
    real(dp),allocatable,intent(out)::theta_opt(:)
    real(dp),intent(out)::minimum
    calls=calls+1;initial_log(calls,:)=initial_theta
    if(opt==3)then
      draw_log(calls,1)=rng%normal();draw_log(calls,2)=rng%uniform()
    end if
    theta_opt=initial_theta;call objective(theta_opt,minimum)
  end subroutine
  subroutine matrix_out(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:,:)
    call vector(name,reshape(a,[size(a)]))
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(output,'(a,1x,*(es25.16e3,1x))')trim(prefix)//name,a
  end subroutine
end program
