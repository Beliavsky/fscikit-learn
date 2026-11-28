program test_sgd_average_bias
  use sklearn_common,only:dp,require
  use sklearn_sgd,only:sgd_classifier
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(sgd_classifier)::binary,multi,initial
  type(csr_matrix)::s
  real(dp)::zero(1,1),pair(2,1)
  real(dp),allocatable::data(:),weights(:),scores(:,:)
  integer,allocatable::ptr(:),indices(:),labels(:),prediction(:)
  integer::i
  character(24)::mode
  call get_command_argument(1,mode)
  zero=0;pair=0
  binary%loss='perceptron';binary%penalty='none';binary%learning_rate='constant'
  binary%eta0=.25_dp;binary%average=1;binary%shuffle=.false.;binary%tol=-1;binary%max_iter=1
  multi=binary;initial=binary
  if(trim(mode)=='memory')then
    allocate(ptr(257),indices(512),data(512),weights(256),labels(256))
    do i=1,256
      ptr(i)=2*i-1;indices(2*i-1:2*i)=[i,500000-i];data(2*i-1:2*i)=[1._dp/(i+1),.5_dp]
      weights(i)=merge(-.25_dp,1._dp,mod(i,4)==0);labels(i)=mod(i,3)
    end do
    ptr(257)=513;s=csr_from_arrays(256,500000,ptr,indices,data)
    multi%max_iter=3
    call multi%fit(s,labels,weights,class_weight=[-.5_dp,0._dp,1._dp])
    call multi%partial_fit(s,labels,sample_weight=weights,class_weight=[-.5_dp,0._dp,1._dp])
    call multi%partial_fit(s,labels,sample_weight=weights,class_weight=[-.5_dp,0._dp,1._dp])
    scores=multi%decision_function(s);prediction=multi%predict(s)
    call require(multi%t_==1281.and.multi%n_iter_==1,'wide averaged classifier clocks')
    call require(all(ieee_is_finite(scores)).and.size(prediction)==256,'wide averaged classifier queries')
    print *,'Large averaged-intercept CSR memory case: PASS';stop
  end if
  call require(len_trim(mode)==0,'unknown averaged-intercept mode')
  call binary%partial_fit(zero,[-5],classes=[-5,7])
  call require(abs(binary%intercept_(1)+.25_dp)<1.e-14_dp,'first averaged binary intercept')
  call binary%partial_fit(zero,[7])
  call require(abs(binary%intercept_(1))<1.e-14_dp,'binary standard intercept remains frozen after averaged publication')
  call binary%partial_fit(zero,[7])
  call require(abs(binary%intercept_(1)-1._dp/12)<1.e-14_dp,'binary running average uses frozen standard bias')
  call multi%partial_fit(zero,[-5],classes=[-5,7,21])
  call multi%partial_fit(zero,[7]);call multi%partial_fit(zero,[7])
  call require(maxval(abs(multi%intercept_-[0._dp,0._dp,-.25_dp]))<1.e-14_dp, &
    'multiclass returned standard intercept overwrites prior average publication')
  call initial%fit(pair,[-5,7],intercept_init=.5_dp)
  call require(abs(initial%intercept_(1)-.25_dp)<1.e-14_dp,'full-fit averaged initializer')
  call initial%partial_fit(zero,[7])
  call require(abs(initial%intercept_(1)-1._dp/3)<1.e-14_dp,'partial fit retains initial standard bias behind full average')
  binary=sgd_classifier();binary%loss='perceptron';binary%penalty='none';binary%learning_rate='constant'
  binary%eta0=.25_dp;binary%average=1;binary%shuffle=.false.;s=csr_from_dense(zero)
  call binary%partial_fit(s,[-5],classes=[-5,7]);call binary%partial_fit(zero,[7])
  call require(abs(binary%intercept_(1)-.12375_dp)<1.e-14_dp,'mixed dense/CSR standard bias and sparse decay')
  print *,'Averaged SGD binary/multiclass intercept buffers and full/partial transitions: PASS'
end program
