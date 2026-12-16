program test_gpc_streams
  use sklearn_common,only:dp,require
  use sklearn_gaussian_process,only:gaussian_process_classifier
  use sklearn_gp_kernels,only:rbf_covariance
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(gaussian_process_classifier)::model,copy
  type(legacy_random_state)::r,s
  real(dp)::x(9,1),warm,left,right
  integer::binary(9),multi(9),i
  character(32)::mode
  x(:,1)=[(real(i-5,dp)/4,i=1,9)];binary=merge(11,-7,x(:,1)>0);multi=[(mod(i-1,3),i=1,9)]
  model%kernel=rbf_covariance(.8_dp);model%n_restarts_optimizer=2;copy=model
  call get_command_argument(1,mode)
  if(mode=='negative_seed')then
    model%random_state=-1;call model%fit(x,binary);error stop 'negative seed accepted'
  end if
  call r%seed(42);warm=r%normal();s=r;model%random_state=-1
  call model%fit(x,binary,random_state=r);call copy%fit(x,binary,random_state=s)
  call require(all(model%optimization_initial_points_==copy%optimization_initial_points_),'GPC binary borrowed restarts')
  left=r%normal();right=s%normal();call require(left==right,'GPC binary borrowed tail')
  s=r;call model%fit(x,multi,random_state=r)
  left=r%normal();right=s%normal();call require(left==right,'GPC multiclass clones leave caller stream unchanged')
  call require(all(model%optimization_initial_points_(:,:,1)==model%optimization_initial_points_(:,:,2)),'GPC OVR independent clones')
  model%multi_class='one_vs_one';s=r;call model%fit(x,multi,random_state=r)
  left=r%normal();right=s%normal();call require(left==right,'GPC OVO clones leave caller stream unchanged')
  print *,'GPC binary and multiclass borrowed streams: PASS'
end program
