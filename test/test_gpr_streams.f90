program test_gpr_streams
  use sklearn_common,only:dp,require
  use sklearn_gaussian_process,only:gaussian_process_regressor
  use sklearn_gp_kernels
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(gaussian_process_regressor)::a,b
  type(legacy_random_state)::r,s
  real(dp)::x(5,1),y(5),warm,left,right
  real(dp),allocatable::p(:,:),q(:,:),multi(:,:,:)
  integer::i
  character(40)::mode
  call get_command_argument(1,mode)
  x(:,1)=[(real(i,dp)/5,i=1,5)];y=sin(x(:,1))
  a%kernel=rbf_covariance(.8_dp);a%n_restarts_optimizer=2;b=a
  if(mode=='negative_seed')then
    a%random_state=-1;call a%fit(x,y);error stop 'negative seed accepted'
  end if
  call r%seed(42);warm=r%normal();s=r
  a%random_state=-1;call a%fit(x,y,random_state=r);call b%fit(x,y,random_state=s)
  call require(all(a%kernel_%theta()==b%kernel_%theta()),'GPR borrowed fitting stream')
  p=a%sample_y(x,3,r);multi=b%sample_y_multi(x,3,s);q=multi(:,1,:)
  call require(all(p==q),'GPR scalar/multi borrowed sample views')
  left=r%normal();right=s%normal();call require(left==right,'GPR shared stream tail')
  multi=a%sample_y_multi(x,0,r)
  call require(size(multi)==0,'GPR zero sample count')
  left=r%normal();right=s%normal();call require(left==right,'GPR zero sample count consumes no draws')
  p=a%sample_y(x);q=a%sample_y(x);call require(all(p==q),'GPR default scalar sampling remains repeatable')
  print *,'GPR borrowed fitting and sampling streams: PASS'
end program
