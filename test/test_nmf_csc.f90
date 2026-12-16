program test_nmf_csc
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:nmf,non_negative_factorization
  use sklearn_csc,only:csc_matrix,csc_from_dense,csr_from_csc
  use sklearn_sparse,only:csr_matrix
  use sklearn_legacy_rng,only:legacy_random_state
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_is_finite
  implicit none
  type(csc_matrix)::x,original,canonical
  type(csr_matrix)::rows
  type(nmf)::model,reference
  type(legacy_random_state)::rng,copy
  real(dp)::data(12,7),first,second
  real(dp),allocatable::w(:,:),wanted(:,:),h(:,:)
  integer::i,j,e,m,ptr,solver,method,nt
  character(32)::mode
  character(8),parameter::initializers(2)=[character(8)::'random','nndsvdar']
  call get_command_argument(1,mode)
  if(mode=='memory_cd'.or.mode=='memory_mu')then
    call memory_case(mode);stop
  end if
  do j=1,7
    do i=1,12
      data(i,j)=abs(sin(.17_dp*i*j))+.1_dp
    end do
  end do
  canonical=csc_from_dense(data);x=canonical;m=x%nnz()
  deallocate(x%data,x%indices);allocate(x%data(2*m+1),x%indices(2*m+1));ptr=1
  do j=1,7
    x%indptr(j)=ptr
    do e=canonical%indptr(j+1)-1,canonical%indptr(j),-1
      x%data(ptr:ptr+1)=canonical%data(e)/2;x%indices(ptr:ptr+1)=canonical%indices(e);ptr=ptr+2
    end do
  end do
  x%indptr(8)=ptr;x%data(ptr)=.125_dp;x%indices(ptr)=1
  original=x;rows=csr_from_csc(x)
  model=nmf(n_components=3,solver='cd',init='random',max_iter=4,tol=0._dp)
  select case(trim(mode))
  case('nan');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
  case('tail_nan');x%data(ptr)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
  case('pointer');x%indptr(2)=0;call model%fit(x)
  case('negative');x%data(1)=-10;call model%fit(x)
  case('unfitted');w=model%transform(x)
  case('width');call model%fit(x);x%n_cols=6;x%indptr=x%indptr(:7);w=model%transform(x)
  case('query_tail_negative');call model%fit(x);x%data(ptr)=-.125_dp;w=model%transform(x)
  case('query_cancelled_negative')
    call model%fit(x);x%data(1)=-1;x%data(2)=2;w=model%transform(x)
  case('csr_cancelled_negative')
    call model%fit(rows);rows%data(1)=-1;rows%data(2)=2;w=model%transform(rows)
  case('');continue
  case default;error stop 'unknown mode'
  end select
  if(len_trim(mode)>0)error stop 'guard unexpectedly accepted'
  do solver=1,2
    do method=1,2
      model=nmf(n_components=3,solver='cd',init=initializers(method),max_iter=4,tol=0._dp, &
        random_state=-1,shuffle=.true.)
      if(solver==2)then
        model%solver='mu';model%beta_loss=2
      end if
      reference=model;call rng%seed(42);first=rng%normal();copy=rng
      w=model%fit_transform(x,random_state=rng);wanted=reference%fit_transform(rows,random_state=copy)
      call require(all(w==wanted).and.all(model%components_==reference%components_),'CSC NMF core reuse')
      w=model%transform(x,random_state=rng);wanted=reference%transform(rows,random_state=copy)
      call require(all(w==wanted),'CSC NMF query core reuse')
      first=rng%normal();second=copy%normal();call require(first==second,'CSC NMF cached Gaussian')
      call require(rng%raw_uint32()==copy%raw_uint32(),'CSC NMF exact raw tail')
    end do
  end do
  call non_negative_factorization(x,w,h,nt,n_components=3,init='random',solver='cd', &
    max_iter=4,tol=0._dp,random_state=7)
  call non_negative_factorization(x,w,h,nt,n_components=3,init='random',solver='mu', &
    max_iter=4,tol=0._dp,random_state=rng)
  call require(all(x%data==original%data).and.all(x%indices==original%indices).and. &
    all(x%indptr==original%indptr),'CSC NMF preserves caller compressed storage')
  print *,'CSC NMF fitting, query and functional overloads: PASS'
contains
  subroutine memory_case(mode)
    character(*),intent(in)::mode
    integer,parameter::n=128,p=500000,k=2
    type(csc_matrix)::design
    type(nmf)::fit
    real(dp),allocatable::w0(:,:),h0(:,:),weights(:,:),query(:,:)
    integer::i
    design%n_rows=n;design%n_cols=p
    allocate(design%indptr(p+1),design%indices(2*n),design%data(2*n))
    design%indptr=2*n+1;design%indptr(:2*n+1)=[(i,i=1,2*n+1)]
    design%indices=[(mod(i-1,n)+1,i=1,2*n)];design%data=1
    allocate(w0(n,k),h0(k,p));w0=1;h0=.2_dp
    fit=nmf(n_components=k,solver='cd',init='custom',max_iter=1,tol=0._dp)
    if(mode=='memory_mu')then
      fit%solver='mu';fit%beta_loss=1
    end if
    weights=fit%fit_transform(design,w0,h0);query=fit%transform(design)
    call require(all(ieee_is_finite(weights)).and.all(ieee_is_finite(query)),'wide CSC finite NMF')
    call require(sum(weights)>0.and.sum(query)>0,'wide CSC nonzero NMF')
    call require(fit%n_features_in_==p,'wide CSC feature count')
    print *,'Large CSC NMF memory case: PASS'
  end subroutine
end program
