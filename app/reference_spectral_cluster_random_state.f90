program reference_spectral_cluster_random_state
 use sklearn_common,only:dp
 use sklearn_cluster,only:spectral_clustering
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 implicit none
 type(spectral_clustering)::model,empty
 type(legacy_random_state)::rng
 type(csr_matrix)::sparse
 real(dp),allocatable::x(:,:)
 real(dp)::tail(8),v
 integer,allocatable::labels(:)
 integer::n,p,components,storage,api,solver,assignment,runs,seed,predraw,repeats,i,j,t,ios
 character(16)::algorithm
 character(20)::assign
 do
  read(*,*,iostat=ios)n,p,components,storage,api,solver,assignment,runs,seed,predraw,repeats
  if(ios/=0)exit
  allocate(x(n,p));do i=1,n;read(*,*)x(i,:);end do
  sparse=csr_from_dense(x)
  algorithm='arpack';if(solver==1)algorithm='lobpcg'
  assign='kmeans';if(assignment==1)assign='discretize';if(assignment==2)assign='cluster_qr'
  call rng%seed(seed);do i=1,predraw;v=rng%normal();end do
  model=empty;model%n_clusters=3;model%n_components=components;model%n_init=runs
  model%eigen_solver=algorithm;model%assign_labels=assign;model%eigen_tol=1.e-10_dp
  model%random_state=-99;model%affinity='precomputed';model%gamma=.4_dp
  if(api==2)model%affinity='rbf'
  if(api==3)model%affinity_function=>kernel
  do t=1,repeats
   if(api==0)then
    if(storage==0)then
     labels=spectral_clustering(x,random_state=rng,n_clusters=3,n_components=components,n_init=runs,eigen_solver=algorithm,eigen_tol=1.e-10_dp,assign_labels=assign)
    else
     labels=spectral_clustering(sparse,random_state=rng,n_clusters=3,n_components=components,n_init=runs,eigen_solver=algorithm,eigen_tol=1.e-10_dp,assign_labels=assign)
    end if
   else
    if(storage==0)then
     if(mod(t,2)==1)then
      labels=model%fit_predict(x,random_state=rng)
     else
      call model%fit(x,random_state=rng);labels=model%labels_
     end if
    else
     if(mod(t,2)==1)then
      labels=model%fit_predict(sparse,random_state=rng)
     else
      call model%fit(sparse,random_state=rng);labels=model%labels_
     end if
    end if
   end if
   write(*,'(*(i0,1x))')labels
   if(api==0)then
    write(*,*);write(*,*)
   else
    write(*,'(*(es26.17e3,1x))')model%embedding_
    write(*,'(*(es26.17e3,1x))')model%affinity_matrix_
   end if
   do j=1,8;tail(j)=rng%normal();end do
   write(*,'(*(es26.17e3,1x))')tail
   do j=1,8;tail(j)=rng%uniform();end do
   write(*,'(*(es26.17e3,1x))')tail
   write(*,'(*(i0,1x))')(rng%raw_uint32(),j=1,8)
  end do
  deallocate(x)
 end do
contains
 real(dp)function kernel(a,b)result(value)
  real(dp),intent(in)::a(:),b(:)
  value=exp(-.4_dp*sum((a-b)**2))
 end function
end program
