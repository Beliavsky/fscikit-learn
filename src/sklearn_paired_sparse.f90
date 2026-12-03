! sklearn 1.6.1 paired distances / sparse normalization; SciPy 1.15.3 CSR
! subtraction and NumPy row reductions (BSD-3-Clause; retained notices).
! Row-local hash storage replaces SciPy's feature-width work arrays (MIT).
module sklearn_paired_sparse
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_ieee_math,only:addsub=>ieee_difference,mul=>ieee_product,div=>ieee_quotient
  use,intrinsic::iso_fortran_env,only:int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  implicit none
  private
  public::paired_sparse_sparse,paired_sparse_dense
contains
  subroutine check_sparse(x)
    type(csr_matrix),intent(in)::x
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'paired measures require nonempty samples and features')
    call require(all(ieee_is_finite(x%data)),'paired CSR data must be finite')
  end subroutine
  logical function canonical(x)result(sorted)
    type(csr_matrix),intent(in)::x
    integer::i,k
    sorted=.false.
    do i=1,x%n_rows
      do k=x%indptr(i)+1,x%indptr(i+1)-1
        if(x%indices(k)<=x%indices(k-1))return
      end do
    end do
    sorted=.true.
  end function
  function row_values(x,i,kind)result(a)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::i,kind
    real(dp),allocatable::a(:)
    real(dp)::norm
    integer::j
    a=x%data(x%indptr(i):x%indptr(i+1)-1)
    if(kind/=3)return
    norm=0
    do j=1,size(a)
      norm=addsub(norm,-mul(a(j),a(j)))
    end do
    if(norm==0)return
    norm=sqrt(norm)
    do j=1,size(a)
      a(j)=div(a(j),norm)
    end do
  end function
  logical function retained(value)result(keep)
    real(dp),intent(in)::value
    keep=.true.
    if(ieee_is_nan(value))return
    keep=value/=0
  end function
  subroutine accumulate(total,value,kind)
    real(dp),intent(inout)::total
    real(dp),intent(in)::value
    integer,intent(in)::kind
    if(kind==2)then
      total=addsub(total,-abs(value))
    else
      total=addsub(total,-mul(value,value))
    end if
  end subroutine
  real(dp) function finish(total,kind)result(value)
    real(dp),intent(in)::total
    integer,intent(in)::kind
    value=total
    if(kind==1)value=sqrt(total)
    if(kind==3)value=mul(.5_dp,total)
  end function
  integer function locate(keys,column)result(slot)
    integer,intent(in)::keys(:),column
    slot=1+int(modulo(int(column,int64)*2654435761_int64,int(size(keys),int64)))
    do while(keys(slot)/=0.and.keys(slot)/=column)
      slot=slot+1;if(slot>size(keys))slot=1
    end do
  end function
  function paired_sparse_sparse(x,y,kind)result(values)
    type(csr_matrix),intent(in)::x,y
    integer,intent(in)::kind
    real(dp),allocatable::values(:),a(:),b(:),left(:),right(:)
    integer,allocatable::keys(:),order(:)
    integer::i,j,k,na,nb,ia,ib,ca,cb,slot,used,capacity,max_entries
    integer(int64)::row_entries
    real(dp)::total,value
    logical::ordered
    call check_sparse(x);call check_sparse(y)
    call require(x%n_cols==y%n_cols,'paired measure feature counts differ')
    call require(x%n_rows==y%n_rows,'paired measures require equal sample counts')
    ordered=canonical(x).and.canonical(y)
    allocate(values(x%n_rows))
    if(.not.ordered)then
      row_entries=0
      do i=1,x%n_rows
        row_entries=max(row_entries,int(x%indptr(i+1)-x%indptr(i),int64)+y%indptr(i+1)-y%indptr(i))
      end do
      row_entries=min(row_entries,int(x%n_cols,int64)) ! Bound distinct keys, including duplicate-heavy rows.
      call require(row_entries<=int(huge(1)/4,int64),'paired sparse row exceeds native storage range')
      max_entries=int(row_entries);capacity=8
      do while(capacity<2*max_entries)
        capacity=capacity*2
      end do
      allocate(keys(capacity),left(capacity),right(capacity),order(max_entries))
      keys=0;left=0;right=0
    end if
    do i=1,x%n_rows
      a=row_values(x,i,kind);b=row_values(y,i,kind);na=size(a);nb=size(b);total=0
      if(ordered)then
        ia=1;ib=1
        do while(ia<=na.or.ib<=nb)
          ca=huge(1);cb=huge(1)
          if(ia<=na)ca=x%indices(x%indptr(i)+ia-1)
          if(ib<=nb)cb=y%indices(y%indptr(i)+ib-1)
          if(ia<=na.and.ib<=nb.and.ca==cb)then
            value=addsub(a(ia),b(ib));ia=ia+1;ib=ib+1
          else if(ia<=na.and.(ib>nb.or.ca<cb))then
            value=addsub(a(ia),0._dp);ia=ia+1
          else
            value=addsub(0._dp,b(ib));ib=ib+1
          end if
          if(retained(value))call accumulate(total,value,kind)
        end do
      else
        used=0
        do j=1,na
          k=x%indices(x%indptr(i)+j-1);slot=locate(keys,k)
          if(keys(slot)==0)then
            keys(slot)=k;used=used+1;order(used)=slot
          end if
          left(slot)=addsub(left(slot),-a(j))
        end do
        do j=1,nb
          k=y%indices(y%indptr(i)+j-1);slot=locate(keys,k)
          if(keys(slot)==0)then
            keys(slot)=k;used=used+1;order(used)=slot
          end if
          right(slot)=addsub(right(slot),-b(j))
        end do
        ! SciPy's general CSR subtraction emits the reverse first-touch chain.
        do j=used,1,-1
          slot=order(j);value=addsub(left(slot),right(slot))
          if(retained(value))call accumulate(total,value,kind)
          keys(slot)=0;left(slot)=0;right(slot)=0
        end do
      end if
      values(i)=finish(total,kind)
    end do
  end function
  function paired_sparse_dense(x,y,kind)result(values)
    type(csr_matrix),intent(in)::x
    real(dp),intent(in)::y(:,:)
    integer,intent(in)::kind
    real(dp),allocatable::values(:),row(:),a(:)
    real(dp)::norm,total,dense_value
    integer::i,j,k
    call check_sparse(x)
    call require(size(y,1)>0.and.size(y,2)>0,'paired measures require nonempty samples and features')
    call require(x%n_cols==size(y,2),'paired measure feature counts differ')
    call require(x%n_rows==size(y,1),'paired measures require equal sample counts')
    call require(all(ieee_is_finite(y)),'paired dense data must be finite')
    allocate(values(x%n_rows),row(x%n_cols))
    do i=1,x%n_rows
      row=0;a=row_values(x,i,kind)
      do j=1,size(a)
        k=x%indices(x%indptr(i)+j-1);row(k)=addsub(row(k),-a(j))
      end do
      norm=1
      if(kind==3)then
        norm=0
        do j=1,x%n_cols
          norm=addsub(norm,-mul(y(i,j),y(i,j)))
        end do
        norm=sqrt(norm)
        if(norm<10*epsilon(1._dp))norm=1
      end if
      total=0
      do j=1,x%n_cols
        dense_value=y(i,j)
        if(kind==3)dense_value=div(dense_value,norm)
        call accumulate(total,addsub(row(j),dense_value),kind)
      end do
      values(i)=finish(total,kind)
    end do
  end function
end module
