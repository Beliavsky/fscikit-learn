program reference_laplacian_csr_driver
  use sklearn_pairwise_measures,only:laplacian_kernel
  use sklearn_kernel_dispatch,only:pairwise_kernels
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:,:),k(:,:),a(:,:),b(:,:)
  real(dp)::gamma
  integer::count,i,ident,storage,mode
  read(*,*)count
  do i=1,count
    read(*,*)ident,storage,mode,gamma;call read_csr(x);call read_csr(y)
    ! mode=0 uses the feature-count default, mode=1 a positive finite scalar.
    if(mode==0.and.x%n_cols>0)gamma=1._dp/x%n_cols
    print *,'case',ident
    select case(storage)
    case(0)
      d=laplacian_kernel(x,y,gamma);k=pairwise_kernels(x,y,metric='laplacian',gamma=gamma)
    case(1)
      b=y%to_dense();d=laplacian_kernel(x,b,gamma);k=pairwise_kernels(x,b,metric='laplacian',gamma=gamma)
    case(2)
      a=x%to_dense();d=laplacian_kernel(a,y,gamma);k=pairwise_kernels(a,y,metric='laplacian',gamma=gamma)
    case(3)
      if(mode==0)then
        d=laplacian_kernel(x);k=pairwise_kernels(x,metric='laplacian')
      else
        d=laplacian_kernel(x,gamma=gamma);k=pairwise_kernels(x,metric='laplacian',gamma=gamma)
      end if
    end select
    print *,'shape',shape(d);print *,'kernel',d;print *,'dispatch',k
    call emit('x',x);call emit('y',y)
  end do
contains
  subroutine read_csr(z)
    type(csr_matrix),intent(out)::z
    integer::nnz
    read(*,*)z%n_rows,z%n_cols,nnz
    allocate(z%indptr(z%n_rows+1),z%indices(nnz),z%data(nnz))
    read(*,*)z%indptr;read(*,*)z%indices;read(*,*)z%data
  end subroutine
  subroutine emit(name,z)
    character(*),intent(in)::name
    type(csr_matrix),intent(in)::z
    print *,name//'_ptr',z%indptr;print *,name//'_idx',z%indices;print *,name//'_data',z%data
  end subroutine
end program
