program reference_gpc_streams
  use sklearn_common,only:dp
  use sklearn_gaussian_process,only:gaussian_process_classifier
  use sklearn_gp_kernels
  use sklearn_gp_optimizer_interfaces,only:gp_objective
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(gaussian_process_classifier)::model
  type(legacy_random_state),target::rng,other
  type(legacy_random_state),pointer::chosen
  real(dp)::x(12,2),query(5,2),draw_log(100,2),normal,uniform,warm
  real(dp),allocatable::theta(:,:)
  integer::labels(12),values(4)=[-7,11,23,41],ops,input,output,nclasses,mode,code,opt,restarts,cache,warm_start,limit,k,i,j,selected,calls
  integer(int64)::seed,bits
  character(1024)::path
  character(32)::prefix
  call get_command_argument(1,path);open(newunit=input,file=trim(path),status='old')
  call get_command_argument(2,path);open(newunit=output,file=trim(path),status='replace')
  read(input,*)ops,seed,cache,nclasses,mode,code,opt,restarts,warm_start,limit
  call seed_legacy_uint32(rng,seed);call other%seed(123);if(cache/=0)warm=rng%normal()
  do i=1,12
    x(i,1)=real(i-6,dp)/5;x(i,2)=cos(x(i,1));labels(i)=values(mod(i-1,nclasses)+1)
  end do
  do i=1,5
    query(i,1)=real(i-3,dp)/3;query(i,2)=cos(query(i,1))+.03_dp
  end do
  model%kernel=constant_covariance(1.2_dp,code==1)*rbf_covariance(.8_dp,code==1)
  if(code==0)then
    block
      real(dp)::bounds(2,2)
      bounds(:,1)=log(.05_dp);bounds(:,2)=log(3._dp);model%kernel=model%kernel%with_bounds(bounds)
    end block
  end if
  model%n_restarts_optimizer=restarts;model%warm_start=warm_start/=0;model%max_iter_predict=limit
  if(mode==1)model%multi_class='one_vs_one'
  select case(opt)
  case(0);model%optimizer='none'
  case(1,3);model%optimizer='callable';model%optimizer_function=>optimizer
  case(2);model%optimizer='fmin_l_bfgs_b'
  end select
  do k=1,ops
    read(input,*)selected;chosen=>null()
    if(selected==1)chosen=>rng
    if(selected==2)chosen=>other
    model%random_state=7;if(selected/=0)model%random_state=-1
    calls=0;draw_log=0;write(prefix,'(i0,a)')k,'_';print '(a,i0)','gpc_stage ',k
    call model%fit(x,labels,random_state=chosen)
    if(allocated(theta))deallocate(theta)
    allocate(theta(model%kernels_(1)%n_dims(),size(model%kernels_)))
    do i=1,size(model%kernels_)
      theta(:,i)=model%kernels_(i)%theta()
    end do
    call vector('theta',reshape(theta,[size(theta)]))
    call vector('initial',reshape(model%optimization_initial_points_,[size(model%optimization_initial_points_)]))
    call vector('points',reshape(model%optimization_points_,[size(model%optimization_points_)]))
    call vector('values',reshape(model%optimization_values_,[size(model%optimization_values_)]))
    call vector('likelihood',[model%log_marginal_likelihood_]);call vector('calls',[real(calls,dp)])
    call vector('callback_draws',reshape(draw_log(:calls,:),[2*calls]))
    block
      real(dp),allocatable::cross(:,:),means(:,:)
      integer::head,ntrain
      allocate(means(size(query,1),size(model%kernels_)))
      do head=1,size(model%kernels_)
        ntrain=model%n_training_samples_(head)
        cross=model%kernels_(head)%matrix(model%x_train_(model%training_indices_(:ntrain,head),:),query)
        means(:,head)=matmul(transpose(cross),model%alpha_(:ntrain,head))
      end do
      call vector('head_means',reshape(means,[size(means)]))
    end block
    call vector('predictions',real(model%predict(query),dp))
    if(mode==0.or.nclasses==2)then
      block
        real(dp),allocatable::proba(:,:)
        proba=model%predict_proba(query);call vector('proba',reshape(proba,[size(proba)]))
      end block
    end if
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
    calls=calls+1
    if(opt==3)then
      draw_log(calls,1)=rng%normal();draw_log(calls,2)=rng%uniform()
    end if
    theta_opt=initial_theta;call objective(theta_opt,minimum)
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(output,'(a,1x,*(es25.16e3,1x))')trim(prefix)//name,a
  end subroutine
end program
