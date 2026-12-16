program test_minibatch_random_state
  use sklearn_common,only:dp,require
  use sklearn_minibatch_nmf,only:mini_batch_nmf
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::iso_fortran_env,only:int64
  implicit none
  type(mini_batch_nmf)::a,b,c
  type(legacy_random_state)::r,s,t,expected
  type(csr_matrix)::rows
  type(csc_matrix)::cols
  real(dp)::x(9,5),w0(9,2),h0(2,5),cached
  real(dp),allocatable::wa(:,:),wb(:,:),wc(:,:)
  integer::i,j
  character(20)::mode
  call get_command_argument(1,mode)
  do j=1,5
    do i=1,9
      x(i,j)=.2_dp+real(mod(i*j,13),dp)/9
    end do
  end do
  rows=csr_from_dense(x);cols=csc_from_dense(x)
  a%n_components=2;a%max_iter=2;a%batch_size=4;a%transform_max_iter=3
  a%fresh_restarts_max_iter=3;a%max_no_improvement=-1;a%tol=0;a%init='random'
  a%random_state=-1
  if(mode=='negative_seed')then
    call a%fit(x)
    error stop 'negative seed was accepted without a borrowed stream'
  end if
  call seed_legacy_uint32(r,4294967295_int64);cached=r%normal();s=r;t=r
  b=a;c=a
  wa=a%fit_transform(x,random_state=r)
  wb=b%fit_transform(rows,random_state=s)
  wc=c%fit_transform(cols,random_state=t)
  call require(maxval(abs(wa-wb))<1.e-10_dp.and.maxval(abs(wa-wc))<1.e-10_dp,'shared stream layouts agree')
  call require(r%normal()==s%normal(),'dense/CSR cached Gaussian tails')
  ! Restart the comparison from the same state, independent of the preceding draw.
  expected=t;wa=c%transform(cols)
  call c%partial_fit(cols,random_state=t)
  call same_tail(t,expected,'queries and subsequent partial fits must not consume randomness')
  w0=.3_dp;h0=.2_dp
  a%init='custom';expected=r
  call a%fit(x,w0,h0,random_state=r)
  call same_tail(r,expected,'custom fit must not consume randomness')
  deallocate(b%components_,b%components_numerator_,b%components_denominator_)
  b%init='nndsvdar';expected=s
  call b%partial_fit(rows,random_state=s)
  call require(s%raw_uint32()/=expected%raw_uint32(),'first partial fit must advance its stream')
  expected=s;call b%partial_fit(rows,random_state=s)
  call same_tail(s,expected,'later partial fit must leave the stream untouched')
  print *,'MiniBatchNMF shared streams: PASS'
contains
  subroutine same_tail(left,right,message)
    type(legacy_random_state),intent(inout)::left,right
    character(*),intent(in)::message
    real(dp)::ln,rn,lu,ru
    integer(int64)::lb,rb
    ln=left%normal();rn=right%normal();lu=left%uniform();ru=right%uniform()
    lb=left%raw_uint32();rb=right%raw_uint32()
    call require(ln==rn.and.lu==ru.and.lb==rb,message)
  end subroutine
end program
