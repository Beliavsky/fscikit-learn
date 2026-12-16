program test_rbm_csc_streams
  use sklearn_common,only:dp,require
  use sklearn_rbm,only:bernoulli_rbm
  use sklearn_csc,only:csc_matrix,csc_from_dense,csr_from_csc
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
  implicit none
  type(bernoulli_rbm)::a,b
  type(csc_matrix)::x
  type(legacy_random_state),target::r,s,other
  real(dp)::data(7,5),cache,left,right
  real(dp),allocatable::p(:,:),q(:,:),scores(:)
  integer::i,j
  character(30)::mode
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  do j=1,5
    do i=1,7
      data(i,j)=real(mod(i*j,2),dp)
    end do
  end do
  x=csc_from_dense(data);a%n_components=3;a%batch_size=4;a%n_iter=2;b=a
  if(mode=='negative_seed')then
    a%random_state=-1;call a%fit(x);error stop 'negative seed accepted'
  end if
  call seed_legacy_uint32(r,4294967295_int64);cache=r%normal();s=r;call other%seed(123)
  call a%partial_fit(x,random_state=r);call b%partial_fit(data,random_state=s)
  p=a%gibbs(x,random_state=other);q=b%gibbs(data)
  call require(all(p==q),'RBM Gibbs retains initial sampling stream')
  call a%fit(x);call b%fit(data)
  p=a%gibbs(x);q=b%gibbs(data)
  call require(all(p==q),'full fit preserves existing sampling stream')
  scores=a%score_samples(x,random_state=r);scores=b%score_samples(data,random_state=s)
  left=r%normal();right=s%normal();call require(left==right,'RBM scores advance constructor stream')
  data(1,1)=ieee_value(0._dp,ieee_quiet_nan);x=csc_from_dense(data)
  p=a%gibbs(x);q=b%gibbs(data);call require(all(p==q),'Gibbs accepts nonfinite observations')
  print *,'CSC RBM and distinct constructor/sampling streams: PASS'
contains
  subroutine memory_case()
    integer,parameter::n=4096,p=100000
    type(bernoulli_rbm)::model
    type(csc_matrix)::x,small
    real(dp),allocatable::values(:,:),score(:)
    integer::i
    x%n_rows=n;x%n_cols=p;allocate(x%indptr(p+1),x%indices(2*n),x%data(2*n))
    x%indptr=2*n+1;x%indptr(:2*n+1)=[(i,i=1,2*n+1)]
    x%indices=[(mod(i-1,n)+1,i=1,2*n)];x%data=.5_dp
    model%n_components=3;model%batch_size=2;model%n_iter=0
    call model%fit(x);values=model%transform(x);call model%partial_fit(x);score=model%score_samples(x)
    call require(all(ieee_is_finite(values)).and.all(ieee_is_finite(score)),'large CSC RBM outputs')
    print *,'Large CSC RBM memory case: PASS'
  end subroutine
end program
