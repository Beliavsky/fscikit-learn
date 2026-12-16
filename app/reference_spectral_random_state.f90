program reference_spectral_random_state
 use sklearn_common,only:dp
 use sklearn_spectral,only:spectral_embedding
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_kernel_dispatch,only:pairwise_kernels
 implicit none
 type(spectral_embedding)::model,empty
 type(legacy_random_state)::rng
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:),z(:,:)
 real(dp)::tail(8),v
 integer::n,p,k,storage,api,solver,norm,drop,seed,predraw,repeats,i,j,t,ios
 character(16)::algorithm
 do
  read(*,*,iostat=ios)n,p,k,storage,api,solver,norm,drop,seed,predraw,repeats
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  sparse=csr_from_dense(x)
  algorithm='arpack';if(solver==1)algorithm='lobpcg'
  call rng%seed(seed);do i=1,predraw;v=rng%normal();end do
  model=empty;model%n_components=k;model%eigen_solver=algorithm;model%eigen_tol=1.e-10_dp
  model%random_state=-99;model%affinity='precomputed';model%gamma=.4_dp;model%n_neighbors=min(7,n-1)
  if(api==2)model%affinity='rbf'
  if(api==3)model%affinity_function=>dense_graph
  if(api==4)model%affinity_function=>sparse_graph
  if(api==5)model%affinity='nearest_neighbors'
  if(api==6)model%affinity='precomputed_nearest_neighbors'
  do t=1,repeats
   if(api==0)then
    if(storage==0)then
     z=spectral_embedding(x,random_state=rng,n_components=k,eigen_solver=algorithm,eigen_tol=1.e-10_dp,norm_laplacian=norm==1,drop_first=drop==1)
    else
     z=spectral_embedding(sparse,random_state=rng,n_components=k,eigen_solver=algorithm,eigen_tol=1.e-10_dp,norm_laplacian=norm==1,drop_first=drop==1)
    end if
   else
    if(storage==0)then
     if(mod(t,2)==1)then
      z=model%fit_transform(x,random_state=rng)
     else
      call model%fit(x,random_state=rng);z=model%embedding_
     end if
    else
     if(mod(t,2)==1)then
      z=model%fit_transform(sparse,random_state=rng)
     else
      call model%fit(sparse,random_state=rng);z=model%embedding_
     end if
    end if
   end if
   write(*,'(*(i0,1x))')size(z,1),size(z,2)
   write(*,'(*(es26.17e3,1x))')z
   do j=1,8;tail(j)=rng%normal();end do
   write(*,'(*(es26.17e3,1x))')tail
   do j=1,8;tail(j)=rng%uniform();end do
   write(*,'(*(es26.17e3,1x))')tail
   write(*,'(*(i0,1x))')(rng%raw_uint32(),j=1,8)
   if(api==0)then
    write(*,'(*(es26.17e3,1x))')x
   else
    write(*,'(*(es26.17e3,1x))')model%affinity_matrix_
   end if
  end do
  deallocate(x)
 end do
contains
 function dense_graph(input)result(graph)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::graph
  if(allocated(input%dense))then
   graph%dense=pairwise_kernels(input%dense,metric='rbf',gamma=.4_dp)
  else
   graph%dense=pairwise_kernels(input%sparse,metric='rbf',gamma=.4_dp)
  end if
 end function
 function sparse_graph(input)result(graph)
  type(composition_matrix),intent(in)::input
  type(composition_matrix)::graph,full
  full=dense_graph(input);graph%sparse=csr_from_dense(full%dense)
 end function
end program
