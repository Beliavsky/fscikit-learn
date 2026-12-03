program reference_paired_sparse_driver
  use sklearn_pairwise_measures,only:paired_euclidean_distances,paired_manhattan_distances,paired_cosine_distances
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:),a(:,:),b(:,:)
  integer::count,i,ident,kind,storage
  read(*,*)count
  do i=1,count
    read(*,*)ident,kind,storage;call read_csr(x);call read_csr(y)
    print *,'case',ident
    select case(storage)
    case(0)
      select case(kind)
      case(1);d=paired_euclidean_distances(x,y)
      case(2);d=paired_manhattan_distances(x,y)
      case(3);d=paired_cosine_distances(x,y)
      end select
    case(1)
      b=y%to_dense()
      select case(kind)
      case(1);d=paired_euclidean_distances(x,b)
      case(2);d=paired_manhattan_distances(x,b)
      case(3);d=paired_cosine_distances(x,b)
      end select
    case(2)
      a=x%to_dense()
      select case(kind)
      case(1);d=paired_euclidean_distances(a,y)
      case(2);d=paired_manhattan_distances(a,y)
      case(3);d=paired_cosine_distances(a,y)
      end select
    end select
    print *,'distance',d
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
    print *,name//'_ptr',z%indptr
    print *,name//'_idx',z%indices
    print *,name//'_data',z%data
  end subroutine
end program
