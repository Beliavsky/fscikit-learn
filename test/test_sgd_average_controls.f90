program test_sgd_average_controls
  use sklearn_common,only:dp,require
  use sklearn_sgd,only:sgd_regressor,sgd_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(sgd_regressor)::r,cold,replaced
  type(sgd_classifier)::c,m,enabled
  type(csr_matrix)::s
  real(dp)::one(1,1),zero(1,1),triple(3,1)
  real(dp),allocatable::data(:),weights(:),target(:),prediction(:),scores(:,:)
  integer,allocatable::ptr(:),indices(:),labels(:)
  integer::i
  character(32)::mode
  call get_command_argument(1,mode)
  one=1;zero=0;triple=0
  r%penalty='none';r%learning_rate='constant';r%eta0=.1_dp;r%fit_intercept=.false.
  r%max_iter=1;r%tol=-1;r%average=1;r%shuffle=.false.;cold=r;replaced=r
  c%loss='perceptron';c%penalty='none';c%learning_rate='constant';c%eta0=.25_dp
  c%max_iter=1;c%tol=-1;c%average=1;c%shuffle=.false.;m=c;enabled=c
  select case(trim(mode))
  case('reg_missing_partial');r%average=0;call r%partial_fit(one,[1._dp]);r%average=1;call r%partial_fit(one,[1._dp])
  case('reg_missing_warm');r%average=0;call r%fit(one,[1._dp]);r%average=1;r%warm_start=.true.;call r%fit(one,[1._dp])
  case('class_missing_partial');c%average=0;call c%partial_fit(zero,[-5],classes=[-5,7]);c%average=1;call c%partial_fit(zero,[7])
  case('memory_reg','memory_class')
    allocate(ptr(257),indices(512),data(512),weights(256),target(256),labels(256))
    do i=1,256
      ptr(i)=2*i-1;indices(2*i-1:2*i)=[i,500000-i];data(2*i-1:2*i)=[1._dp/(i+1),.5_dp]
      weights(i)=merge(-.25_dp,1._dp,mod(i,4)==0);target(i)=sin(real(i,dp));labels(i)=mod(i,3)
    end do
    ptr(257)=513;s=csr_from_arrays(256,500000,ptr,indices,data)
    if(trim(mode)=='memory_reg')then
      call r%fit(s,target,weights);r%average=0;call r%fit(s,target,weights)
      r%average=7;call r%partial_fit(s,target,weights)
      r%average=0;r%warm_start=.true.;call r%fit(s,target,weights)
      r%average=1;call r%partial_fit(s,target,weights);prediction=r%predict(s)
      call require(r%t_==513.and.all(ieee_is_finite(prediction)),'wide regressor average lifecycle')
    else
      call m%fit(s,labels,weights);m%average=0;call m%fit(s,labels,weights)
      m%average=7;call m%partial_fit(s,labels,sample_weight=weights)
      m%average=0;m%warm_start=.true.;call m%fit(s,labels,weights)
      m%average=1;call m%partial_fit(s,labels,sample_weight=weights);scores=m%decision_function(s)
      call require(m%t_==513.and.all(ieee_is_finite(scores)),'wide classifier average lifecycle')
    end if
    print *,'Large averaging-control CSR memory case: PASS';stop
  end select
  call require(len_trim(mode)==0,'average lifecycle guard unexpectedly accepted')
  call r%partial_fit(one,[1._dp]);r%average=0;call r%partial_fit(one,[1._dp])
  r%average=1;call r%partial_fit(one,[1._dp])
  call require(abs(r%coef_(1)-.19_dp)<1.e-14_dp,'off/on preserves private standard coefficients')
  r%average=5000;call r%partial_fit(one,[1._dp]);r%average=0;call r%partial_fit(one,[1._dp])
  r%average=1;call r%partial_fit(one,[1._dp])
  call require(abs(r%coef_(1)-.226585_dp)<1.e-14_dp,'delayed public standard coefficients update while averaging is off')
  call cold%fit(one,[1._dp]);cold%average=0;call cold%fit(one,[0._dp])
  cold%average=1;call cold%partial_fit(one,[1._dp])
  call require(abs(cold%coef_(1)-.145_dp)<1.e-14_dp,'cold unaveraged refit retains previous averaging buffers')
  call replaced%fit(one,[1._dp]);replaced%coef_=[.5_dp];replaced%average=0;replaced%warm_start=.true.
  call replaced%fit(one,[0._dp]);replaced%average=1;call replaced%partial_fit(one,[1._dp])
  call require(abs(replaced%coef_(1)-.145_dp)<1.e-14_dp,'detached public replacement leaves stored mean/standard buffers')
  call c%partial_fit(zero,[-5],classes=[-5,7]);c%average=0;call c%partial_fit(zero,[7])
  c%average=1;call c%partial_fit(zero,[7])
  call require(abs(c%intercept_(1)+1._dp/12)<1.e-14_dp,'binary intercept off/on preserves private averages')
  c%average=5000;call c%partial_fit(zero,[7]);c%average=0;call c%partial_fit(zero,[-5])
  c%average=1;call c%partial_fit(zero,[7])
  call require(abs(c%intercept_(1)+1._dp/36)<1.e-14_dp,'binary threshold changes retain Source scalar buffers')
  call m%partial_fit(zero,[-5],classes=[-5,7,21]);m%average=5000;call m%partial_fit(zero,[7])
  m%average=0;call m%partial_fit(zero,[7]);m%average=1;call m%partial_fit(zero,[7])
  call require(maxval(abs(m%intercept_-[-.25_dp,.25_dp,-.25_dp]))<1.e-14_dp,'multiclass standard/average intercept alias')
  m%average=0;call m%fit(triple,[-5,7,21]);m%average=1;call m%partial_fit(zero,[7])
  call require(maxval(abs(m%intercept_-[-.25_dp,.25_dp,-.25_dp]))<1.e-14_dp,'cold classifier refit retains private buffers')
  enabled%average=0;call enabled%fit(triple(:2,:),[-5,7])
  enabled%average=1;enabled%warm_start=.true.;call enabled%fit(triple(:2,:),[-5,7])
  call require(abs(enabled%intercept_(1)+.125_dp)<1.e-14_dp,'classifier warm full fit may initialize averaging buffers')
  print *,'SGD averaging thresholds, off/on, retained buffers and public replacements: PASS'
end program
