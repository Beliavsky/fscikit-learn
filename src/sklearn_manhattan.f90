! sklearn 1.6.1 metrics/pairwise.py and _pairwise_fast.pyx (BSD-3-Clause).
! SciPy 1.15.3 CSR sorting/coalescing retains its existing BSD attribution.
! Owned typed adapters and preserved IEEE state are original MIT contributions.
module sklearn_manhattan
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_libsvm_sparse,only:svm_sorted
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite
  use,intrinsic::ieee_exceptions
  implicit none
  private
  public::manhattan_distances
  interface manhattan_distances
    module procedure manhattan_dd,manhattan_ss,manhattan_sd,manhattan_ds
  end interface
contains
  subroutine quiet(modes,flags)
    logical,intent(out)::modes(size(ieee_all)),flags(size(ieee_all))
    call ieee_get_flag(ieee_all,flags)
    call ieee_get_halting_mode(ieee_all,modes)
    call ieee_set_halting_mode(ieee_all,.false.)
  end subroutine
  subroutine restore(modes,flags)
    logical,intent(in)::modes(size(ieee_all)),flags(size(ieee_all))
    call ieee_set_halting_mode(ieee_all,modes)
    call ieee_set_flag(ieee_all,flags)
  end subroutine
  subroutine check_dense(x)
    real(dp),intent(in)::x(:,:)
    call require(size(x,1)>0.and.size(x,2)>0,'Manhattan inputs must have samples and features')
    call require(all(ieee_is_finite(x)),'Manhattan inputs must be finite')
  end subroutine
  subroutine check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'Manhattan inputs must have samples and features')
    call require(all(ieee_is_finite(x%data)),'Manhattan CSR inputs must be finite')
  end subroutine
  function canonical_rows(x)result(z)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z
    integer::i,k,first,last,start,dest
    z=svm_sorted(x);dest=1
    do i=1,z%n_rows
      first=z%indptr(i);last=z%indptr(i+1)-1
      z%indptr(i)=dest;start=dest
      do k=first,last
        if(dest>start)then
          if(z%indices(dest-1)==z%indices(k))then
            z%data(dest-1)=z%data(dest-1)+z%data(k);cycle
          end if
        end if
        z%indices(dest)=z%indices(k);z%data(dest)=z%data(k);dest=dest+1
      end do
    end do
    z%indptr(z%n_rows+1)=dest
    z%indices=z%indices(:dest-1);z%data=z%data(:dest-1)
  end function
  function csr_distances(a,b)result(values)
    type(csr_matrix),intent(in)::a,b
    real(dp),allocatable::values(:,:)
    type(csr_matrix)::x,y
    real(dp)::distance
    integer::i,j,k,l,ke,le
    call check_sparse(a);call check_sparse(b)
    call require(a%n_cols==b%n_cols,'Manhattan feature counts differ')
    ! Source canonicalizes in-place; native intent(in) storage remains immutable.
    ! Validate before coalescing, since finite duplicates can sum to infinity.
    x=canonical_rows(a);y=canonical_rows(b)
    allocate(values(x%n_rows,y%n_rows))
    do j=1,y%n_rows
      do i=1,x%n_rows
        k=x%indptr(i);ke=x%indptr(i+1);l=y%indptr(j);le=y%indptr(j+1);distance=0
        do while(k<ke.and.l<le)
          if(x%indices(k)==y%indices(l))then
            distance=distance+abs(x%data(k)-y%data(l));k=k+1;l=l+1
          else if(x%indices(k)<y%indices(l))then
            distance=distance+abs(x%data(k));k=k+1
          else
            distance=distance+abs(y%data(l));l=l+1
          end if
        end do
        do while(k<ke)
          distance=distance+abs(x%data(k));k=k+1
        end do
        do while(l<le)
          distance=distance+abs(y%data(l));l=l+1
        end do
        values(i,j)=distance
      end do
    end do
  end function
  function manhattan_ss(x,y)result(values)
    type(csr_matrix),intent(in)::x
    type(csr_matrix),optional,intent(in)::y
    real(dp),allocatable::values(:,:)
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call quiet(modes,flags)
    if(present(y))then
      values=csr_distances(x,y)
    else
      values=csr_distances(x,x)
    end if
    call restore(modes,flags)
  end function
  function manhattan_sd(x,y)result(values)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    real(dp),allocatable::values(:,:)
    type(csr_matrix)::b
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call quiet(modes,flags);call check_dense(y)
    b=csr_from_dense(y);values=csr_distances(x,b)
    call restore(modes,flags)
  end function
  function manhattan_ds(x,y)result(values)
    real(dp),intent(in)::x(:,:)
    type(csr_matrix),intent(in)::y
    real(dp),allocatable::values(:,:)
    type(csr_matrix)::a
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call quiet(modes,flags);call check_dense(x)
    a=csr_from_dense(x);values=csr_distances(a,y)
    call restore(modes,flags)
  end function
  function manhattan_dd(x,y)result(values)
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::y(:,:)
    real(dp),allocatable::values(:,:)
    real(dp)::distance
    integer::i,j,k,n
    logical::modes(size(ieee_all)),flags(size(ieee_all))
    call quiet(modes,flags);call check_dense(x)
    n=size(x,1)
    if(present(y))then
      call check_dense(y)
      call require(size(x,2)==size(y,2),'Manhattan feature counts differ')
      n=size(y,1)
    end if
    allocate(values(size(x,1),n))
    do j=1,n
      do i=1,size(x,1)
        distance=0
        if(present(y))then
          do k=1,size(x,2)
            distance=distance+abs(x(i,k)-y(j,k))
          end do
        else
          do k=1,size(x,2)
            distance=distance+abs(x(i,k)-x(j,k))
          end do
        end if
        values(i,j)=distance
      end do
    end do
    call restore(modes,flags)
  end function
end module
