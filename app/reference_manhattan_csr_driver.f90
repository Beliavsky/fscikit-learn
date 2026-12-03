program reference_manhattan_csr_driver
  use sklearn_metrics,only:manhattan_distances
  use sklearn_sparse,only:csr_matrix
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_exceptions
  implicit none
  type(csr_matrix)::x,y
  real(dp),allocatable::d(:,:),a(:,:),b(:,:)
  logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  integer::count,i,ident,storage
  read(*,*)count
  do i=1,count
    read(*,*)ident,storage;call read_csr(x);call read_csr(y)
    if(storage==1.or.storage==4)b=y%to_dense()
    if(storage==2.or.storage==4.or.storage==5)a=x%to_dense()
    call ieee_set_flag(ieee_all,.false.)
    call ieee_set_flag(ieee_inexact,mod(ident,2)==0)
    call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
    select case(storage)
    case(0);d=manhattan_distances(x,y)
    case(1);d=manhattan_distances(x,b)
    case(2);d=manhattan_distances(a,y)
    case(3);d=manhattan_distances(x)
    case(4);d=manhattan_distances(a,b)
    case(5);d=manhattan_distances(a)
    end select
    call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
    call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'Manhattan IEEE state changed')
    print *,'case',ident;print *,'shape',shape(d);print *,'distance',d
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
