program test_sgd_one_class_controls
  use sklearn_sgd_one_class,only:sgd_one_class_svm
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(sgd_one_class_svm)::model
  type(csr_matrix)::sparse
  real(dp)::one(1,1),two(1,2)
  integer::i,j
  integer,parameter::averages(6)=[1,0,0,7,0,1]
  real(dp),parameter::coefs(6)=[.1_dp,.0975_dp,.0950625_dp,.0975_dp,.0950625_dp,.09466640625_dp]
  real(dp),parameter::offsets(6)=[-.05_dp,0._dp,.05_dp,0._dp,.05_dp,-1._dp/30]
  real(dp),allocatable::data(:),scores(:)
  integer,allocatable::ptr(:),indices(:)
  character(32)::mode
  call get_command_argument(1,mode)
  one=1;two=1
  model%learning_rate='constant';model%eta0=.1_dp;model%nu=.5_dp
  model%max_iter=1;model%tol=-1;model%shuffle=.false.
  select case(trim(mode))
  case('missing_dense')
    call model%partial_fit(one);model%average=1;call model%partial_fit(one)
    error stop 'missing standard buffers unexpectedly accepted'
  case('missing_sparse')
    sparse=csr_from_dense(one);call model%partial_fit(sparse)
    model%average=1;call model%partial_fit(sparse)
    error stop 'missing sparse standard buffers unexpectedly accepted'
  case('feature_history')
    model%average=1;call model%fit(one);model%average=0;call model%fit(two)
    model%average=1;call model%partial_fit(two)
    error stop 'incompatible retained buffers unexpectedly accepted'
  case('memory')
    allocate(ptr(257),indices(512),data(512))
    do i=1,256
      ptr(i)=2*i-1;indices(2*i-1:2*i)=[i,500000];data(2*i-1:2*i)=[.5_dp,1._dp]
    end do
    ptr(257)=513;sparse=csr_from_arrays(256,500000,ptr,indices,data)
    model%average=1;call model%fit(sparse)
    model%average=0;call model%fit(sparse)
    model%average=7;call model%partial_fit(sparse)
    model%average=0;model%warm_start=.true.;call model%fit(sparse)
    model%average=1;call model%partial_fit(sparse);scores=model%decision_function(sparse)
    call require(all(ieee_is_finite(scores)).and.model%t_==513,'wide one-class lifecycle')
    print *,'Wide CSR one-class averaging controls: PASS';stop
  end select
  call require(len_trim(mode)==0,'unknown one-class control test mode')
  do i=1,6
    model%average=averages(i);call model%partial_fit(one)
    call require(abs(model%coef_(1)-coefs(i))<1.e-14_dp,'one-class toggle coefficient trace')
    call require(abs(model%offset_-offsets(i))<1.e-14_dp,'one-class toggle offset trace')
    call require(model%t_==i+1,'one-class toggle sample clock')
  end do
  do j=0,1
    model%warm_start=.false.;model%average=1;call model%fit(one)
    model%average=0;model%warm_start=j==1;call model%fit(one)
    model%average=1;call model%partial_fit(one)
    call require(abs(model%coef_(1)-merge(.0975_dp,.09875_dp,j==1))<1.e-14_dp,'one-class refit coefficient history')
    call require(abs(model%offset_+.025_dp)<1.e-14_dp,'one-class refit private offset history')
  end do
  model%warm_start=.false.;model%average=0;call model%fit(one)
  model%warm_start=.true.;model%average=1;call model%fit(one)
  call require(abs(model%coef_(1)-.0975_dp)<1.e-14_dp.and.abs(model%offset_)<1.e-14_dp,'one-class warm initialization')
  print *,'One-class averaging thresholds, off/on and refit histories: PASS'
end program
