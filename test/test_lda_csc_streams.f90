program test_lda_csc_streams
  use sklearn_common,only:dp,require
  use sklearn_lda,only:latent_dirichlet_allocation
  use sklearn_legacy_rng,only:legacy_random_state,seed_legacy_uint32
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_dense
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  implicit none
  type(latent_dirichlet_allocation)::a,b,c
  type(legacy_random_state),target::r,s,t,other
  type(csr_matrix)::rows
  type(csc_matrix)::cols
  real(dp)::x(9,5),cache,left,right
  real(dp),allocatable::wa(:,:),wb(:,:),wc(:,:)
  integer::i,j
  character(30)::mode
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  do j=1,5
    do i=1,9
      x(i,j)=real(mod(i*j,7),dp)
    end do
  end do
  rows=csr_from_dense(x);cols=csc_from_dense(x)
  a%n_components=3;a%max_iter=2;a%max_doc_update_iter=5;a%random_state=-1;b=a;c=a
  if(mode=='negative_seed')then
    call a%fit(cols)
    error stop 'negative integer seed accepted'
  end if
  call seed_legacy_uint32(r,4294967295_int64);cache=r%normal();s=r;t=r;call other%seed(123)
  wa=a%fit_transform(x,random_state=r);wb=b%fit_transform(rows,random_state=s);wc=c%fit_transform(cols,random_state=t)
  call require(maxval(abs(wa-wb))<1.e-10_dp.and.maxval(abs(wa-wc))<1.e-10_dp,'LDA shared streams across storage')
  call a%partial_fit(x);call b%partial_fit(rows,random_state=other);call c%partial_fit(cols)
  call require(maxval(abs(a%components_-b%components_))<1.e-10_dp.and.maxval(abs(a%components_-c%components_))<1.e-10_dp,'LDA retains fitted stream')
  left=r%normal();right=s%normal();call require(left==right,'LDA cached Gaussian state')
  s=t;wa=c%transform(cols);left=c%score(cols);right=c%perplexity(cols)
  left=t%normal();right=s%normal();call require(left==right,'LDA queries consume no random draws')
  print *,'CSC LDA and retained random streams: PASS'
contains
  subroutine memory_case()
    integer,parameter::n=2048,p=50000
    type(latent_dirichlet_allocation)::model
    type(csc_matrix)::x
    integer::i
    real(dp),allocatable::docs(:,:)
    x%n_rows=n;x%n_cols=p
    allocate(x%indptr(p+1),x%indices(2*n),x%data(2*n))
    x%indptr=2*n+1;x%indptr(:2*n+1)=[(i,i=1,2*n+1)]
    x%indices=[(mod(i-1,n)+1,i=1,2*n)];x%data=1
    model%n_components=3;model%max_iter=1;model%max_doc_update_iter=2;model%batch_size=n
    docs=model%fit_transform(x);call model%partial_fit(x);docs=model%transform(x)
    call require(all(ieee_is_finite(docs)),'large CSC LDA factors finite')
    call require(maxval(abs(sum(docs,dim=2)-1))<1.e-12_dp,'large CSC LDA normalized queries')
    print *,'Large CSC LDA memory case: PASS'
  end subroutine
end program
