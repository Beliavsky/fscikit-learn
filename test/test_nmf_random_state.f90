program test_nmf_random_state
  use sklearn_common,only:dp,require
  use sklearn_decomposition,only:nmf,non_negative_factorization
  use sklearn_sparse,only:csr_from_dense
  use sklearn_legacy_rng,only:legacy_random_state
  implicit none
  type(nmf)::model,repeat
  type(legacy_random_state)::rng,copy
  real(dp)::x(12,7),first,second
  real(dp),allocatable::w(:,:),again(:,:),h(:,:)
  integer::i,j,method,storage,nt
  character(8),parameter::methods(2)=[character(8)::'random','nndsvdar']
  do j=1,7
    do i=1,12
      x(i,j)=abs(sin(.17_dp*i*j))+.1_dp
    end do
  end do
  do method=1,2
    do storage=0,1
      model=nmf(n_components=3,solver='cd',init=methods(method),max_iter=4,tol=0._dp,shuffle=.true.,random_state=-1)
      repeat=model;call rng%seed(42);first=rng%normal();copy=rng
      if(storage==0)then
        w=model%fit_transform(x,random_state=rng);again=repeat%fit_transform(x,random_state=copy)
      else
        w=model%fit_transform(csr_from_dense(x),random_state=rng)
        again=repeat%fit_transform(csr_from_dense(x),random_state=copy)
      end if
      call require(all(w==again).and.all(model%components_==repeat%components_),'NMF stream replay')
      w=model%transform(x,random_state=rng);again=repeat%transform(x,random_state=copy)
      call require(all(w==again),'NMF shuffled transform stream replay')
      first=rng%normal();second=copy%normal();call require(first==second,'NMF cached Gaussian tail')
      call require(rng%raw_uint32()==copy%raw_uint32(),'NMF exact raw RNG tail')
    end do
  end do
  call rng%seed(42);copy=rng;h=model%components_
  call non_negative_factorization(x,w,h,nt,n_components=3,init='random',solver='mu',update_h=.false., &
    h0=model%components_,random_state=rng,max_iter=4,tol=0._dp)
  call require(rng%raw_uint32()==copy%raw_uint32(),'NMF fixed-H MU consumes no randomness')
  print *,'NMF borrowed initialization, CD and transforms: PASS'
end program
