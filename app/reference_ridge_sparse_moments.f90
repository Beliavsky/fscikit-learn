program reference_ridge_sparse_moments
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  use sklearn_ridge_sparse_moments,only:ridge_row_scale,ridge_sparse_product,ridge_sparse_mean,ridge_numpy_sum
  use sklearn_blas_reduction,only:ddot_lanes
  implicit none
  type(csr_matrix)::x,s
  integer,allocatable::ptr(:),cols(:)
  real(dp),allocatable::data(:),scale(:),values(:),g(:,:),mean(:)
  integer::n,p,nnz,i
  read(*,*)n,p,nnz
  allocate(ptr(n+1),cols(nnz),data(nnz),scale(n))
  read(*,*)ptr;read(*,*)cols;read(*,*)data;read(*,*)scale
  x=csr_from_arrays(n,p,ptr,cols,data);s=ridge_row_scale(x,scale)
  call emit('ptr',reshape(real(s%indptr,dp),[1,size(s%indptr)]))
  call emit('cols',reshape(real(s%indices,dp),[1,size(s%indices)]))
  call emit('data',reshape(s%data,[1,size(s%data)]))
  g=ridge_sparse_product(x,.true.);call emit('gram_raw',g)
  g=ridge_sparse_product(x,.false.);call emit('cov_raw',g)
  g=ridge_sparse_product(s,.true.);call emit('gram_scaled',g)
  g=ridge_sparse_product(s,.false.);call emit('cov_scaled',g)
  mean=ridge_sparse_mean(s,scale,ddot_lanes(scale,scale),.true.);call emit('gram_mean',reshape(mean,[1,p]))
  mean=ridge_sparse_mean(s,scale,ddot_lanes(scale,scale),.false.);call emit('cov_mean',reshape(mean,[1,p]))
  call emit('mass',reshape([ddot_lanes(scale,scale)],[1,1]))
  call emit('sum',reshape([ridge_numpy_sum(data)],[1,1]))
  call emit('preserved',reshape(real([merge(1,0,all(x%indptr==ptr)),merge(1,0,all(x%indices==cols)), &
    merge(1,0,all(x%data==data))],dp),[1,3]))
contains
  subroutine emit(field,a)
    character(*),intent(in)::field
    real(dp),intent(in)::a(:,:)
    print *,field,size(a,1),size(a,2)
    write(*,'(*(ES26.17E3,1X))')reshape(a,[size(a)])
  end subroutine
end program
