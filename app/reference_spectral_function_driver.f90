program reference_spectral_function_driver
 use sklearn_common,only:dp,require
 use sklearn_spectral,only:spectral_embedding
 use sklearn_sparse,only:csr_matrix
 implicit none
 type(csr_matrix)::sparse,original_sparse
 real(dp),allocatable::a(:,:),original(:,:),z(:,:)
 integer::storage,n,p,nnz,count,normalized,drop,ios,i
 do
  read(*,*,iostat=ios)storage,n,p,nnz,count,normalized,drop
  if(ios/=0)exit
  if(storage==0)then
   allocate(a(n,p))
   do i=1,n
    read(*,*)a(i,:)
   end do
   original=a;z=spectral_embedding(a,count,normalized==1,drop==1)
   call require(all(a==original),'spectral function mutated dense input')
   deallocate(a,original)
  else
   sparse%n_rows=n;sparse%n_cols=p
   allocate(sparse%indptr(n+1),sparse%indices(nnz),sparse%data(nnz))
   read(*,*)sparse%indptr
   read(*,*)sparse%indices
   read(*,*)sparse%data
   original_sparse=sparse;z=spectral_embedding(sparse,count,normalized==1,drop==1)
   call require(all(sparse%indptr==original_sparse%indptr).and.all(sparse%indices==original_sparse%indices).and. &
    all(sparse%data==original_sparse%data),'spectral function mutated CSR input')
   deallocate(sparse%indptr,sparse%indices,sparse%data)
  end if
  print *,size(z,1),size(z,2)
  do i=1,size(z,1)
   print '(*(es26.17e3,1x))',z(i,:)
  end do
 end do
end program
