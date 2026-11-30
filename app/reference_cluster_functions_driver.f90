program reference_cluster_functions_driver
 use sklearn_common,only:dp,require
 use sklearn_dbscan,only:dbscan,dbscan_result
 use sklearn_cluster,only:mean_shift,mean_shift_result
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(dbscan_result)::density
 type(mean_shift_result)::modes
 type(csr_matrix)::sparse,original_sparse
 real(dp),allocatable::x(:,:),original(:,:),seeds(:,:),weights(:)
 real(dp)::eps,power,bandwidth
 integer::op,n,p,storage,weighted,nseeds,nnz,seed_width,ios,i,min_samples,leaf_size,given,bin,freq,all_points,limit
 character(20)::metric,algorithm
 do
  read(*,*,iostat=ios)op,n,p,storage,weighted,nseeds,nnz,seed_width
  if(ios/=0)exit
  if(op==1)then
   read(*,*)eps,min_samples,metric,algorithm,leaf_size,power
  else
   read(*,*)given,bandwidth,bin,freq,all_points,limit
  end if
  if(storage==0)then
   allocate(x(n,p))
   do i=1,n
    read(*,*)x(i,:)
   end do
   original=x
  else
   sparse%n_rows=n;sparse%n_cols=p
   allocate(sparse%indptr(n+1),sparse%indices(nnz),sparse%data(nnz))
   read(*,*)sparse%indptr
   read(*,*)sparse%indices
   read(*,*)sparse%data
   original_sparse=sparse
  end if
  if(weighted==1)then
   allocate(weights(n));read(*,*)weights
  end if
  if(nseeds>0)then
   allocate(seeds(nseeds,seed_width))
   do i=1,nseeds
    read(*,*)seeds(i,:)
   end do
  end if
  if(op==1)then
   if(storage==0)then
    density=dbscan(x,eps,min_samples,trim(metric),trim(algorithm),leaf_size,power,weights)
   else
    density=dbscan(sparse,eps,min_samples,trim(metric),trim(algorithm),leaf_size,power,weights)
   end if
   print *,size(density%core_sample_indices)
   print *,density%core_sample_indices
   print *,density%labels
  else
   if(given==1)then
    modes=mean_shift(x,bandwidth,seeds,bin==1,freq,all_points==1,limit)
   else
    modes=mean_shift(x,seeds=seeds,bin_seeding=bin==1,min_bin_freq=freq,cluster_all=all_points==1,max_iter=limit)
   end if
   print *,size(modes%cluster_centers,1),size(modes%cluster_centers,2)
   do i=1,size(modes%cluster_centers,1)
    print '(*(es26.17e3,1x))',modes%cluster_centers(i,:)
   end do
   print *,modes%labels
  end if
  if(storage==0)then
   call require(all(x==original),'cluster function mutated feature input')
   deallocate(x,original)
  else
   call require(all(sparse%indptr==original_sparse%indptr).and.all(sparse%indices==original_sparse%indices).and. &
    all(sparse%data==original_sparse%data),'cluster function mutated CSR input')
   deallocate(sparse%indptr,sparse%indices,sparse%data)
  end if
  if(allocated(seeds))deallocate(seeds)
  if(allocated(weights))deallocate(weights)
 end do
end program
