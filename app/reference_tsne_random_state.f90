program reference_tsne_random_state
 use sklearn_common,only:dp
 use sklearn_tsne,only:tsne
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(tsne)::model,empty
 type(legacy_random_state)::rng
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:),initial(:,:),z(:,:)
 real(dp)::tail(8),v
 integer::n,p,k,storage,method,metric,initmode,seed,predraw,control,repeats,i,j,t,ios
 do
  read(*,*,iostat=ios)n,p,k,storage,method,metric,initmode,seed,predraw,control,repeats
  if(ios/=0)exit
  allocate(x(n,p),initial(n,k))
  do i=1,n;read(*,*)x(i,:);end do
  do i=1,n;read(*,*)initial(i,:);end do
  sparse=csr_from_dense(x,metric==2)
  model=empty;model%n_components=k;model%random_state=-99
  model%init='random';if(initmode==1)model%init='pca'
  if(initmode==3)model%init_embedding=initial
  model%method='exact';if(method==1)model%method='barnes_hut'
  model%metric='euclidean'
  if(metric==1)model%metric_function=>weighted
  if(metric==2)model%metric='precomputed'
  model%perplexity=2.5_dp;model%max_iter=300;model%early_exaggeration=1;model%learning_rate=.1_dp
  model%min_grad_norm=1;if(control==1)model%min_grad_norm=0
  call rng%seed(seed);do i=1,predraw;v=rng%normal();end do
  do t=1,repeats
   if(storage==0)then
    if(initmode==2)then
     z=model%fit_transform(x,init=initial,random_state=rng)
    else if(mod(t,2)==1)then
     z=model%fit_transform(x,random_state=rng)
    else
     call model%fit(x,random_state=rng);z=model%embedding_
    end if
   else
    if(initmode==2)then
     z=model%fit_transform(sparse,init=initial,random_state=rng)
    else if(mod(t,2)==1)then
     z=model%fit_transform(sparse,random_state=rng)
    else
     call model%fit(sparse,random_state=rng);z=model%embedding_
    end if
   end if
   write(*,'(*(i0,1x))')model%n_features_in_,model%n_iter_,size(z,2)
   write(*,'(*(es26.17e3,1x))')z
   write(*,'(*(es26.17e3,1x))')model%kl_divergence_,model%learning_rate_
   do j=1,8;tail(j)=rng%normal();end do
   write(*,'(*(es26.17e3,1x))')tail
   do j=1,8;tail(j)=rng%uniform();end do
   write(*,'(*(es26.17e3,1x))')tail
   write(*,'(*(i0,1x))')(rng%raw_uint32(),j=1,8)
  end do
  deallocate(x,initial)
 end do
contains
 real(dp)function weighted(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  integer::j
  value=0
  do j=1,size(a);value=value+(mod(j-1,3)+1)*abs(a(j)-b(j));end do
 end function
end program
