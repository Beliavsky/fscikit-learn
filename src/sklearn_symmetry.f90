! sklearn 1.6.1 utils/validation.py and NumPy 2.2.6 isclose contracts.
! Sparse merge/accumulator ordering follows SciPy 1.15.3 sparsetools/csr.h.
! Retained sklearn, NumPy and scipy-sparsetools BSD notices apply.
! Owned outputs, typed adapters and IEEE-state isolation are MIT integration.
module sklearn_symmetry
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_active_prefix
  use,intrinsic::iso_fortran_env,only:int64,error_unit
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::check_symmetric
  interface check_symmetric
    module procedure symmetric_dense,symmetric_csr,symmetric_csc
  end interface
contains
  subroutine symmetry_action(symmetric,raise_warning,raise_exception,was_symmetric)
    logical,intent(in)::symmetric
    logical,intent(in),optional::raise_warning,raise_exception
    logical,intent(out),optional::was_symmetric
    logical::warn,fail
    if(present(was_symmetric))was_symmetric=symmetric
    if(symmetric)return
    fail=.false.;if(present(raise_exception))fail=raise_exception
    call require(.not.fail,'Array must be symmetric')
    warn=.true.;if(present(raise_warning))warn=raise_warning
    if(warn)write(error_unit,'(a)')'fscikit-learn warning: array is not symmetric; averaging with its transpose'
  end subroutine

  function symmetric_dense(array,tol,raise_warning,raise_exception,was_symmetric)result(out)
    real(dp),intent(in)::array(:,:)
    real(dp),intent(in),optional::tol
    logical,intent(in),optional::raise_warning,raise_exception
    logical,intent(out),optional::was_symmetric
    real(dp),allocatable::out(:,:)
    real(dp)::tolerance,a,b
    logical::symmetric,close
    integer::i,j
    type(ieee_status_type)::saved
    call require(size(array,1)==size(array,2),'check_symmetric requires a square matrix')
    tolerance=1.e-10_dp;if(present(tol))tolerance=tol
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    symmetric=.true.
    do j=1,size(array,2)
      do i=1,size(array,1)
        a=array(i,j);b=array(j,i);close=.false.
        if(.not.ieee_is_nan(a).and..not.ieee_is_nan(b))then
          close=a==b
          if(ieee_is_finite(b))close=close.or.abs(a-b)<=tolerance+1.e-5_dp*abs(b)
        endif
        symmetric=symmetric.and.close
      enddo
    enddo
    out=array
    if(.not.symmetric)then
      do j=1,size(array,2)
        do i=1,size(array,1)
          out(i,j)=.5_dp*(array(i,j)+array(j,i))
        enddo
      enddo
    endif
    call ieee_set_status(saved)
    call symmetry_action(symmetric,raise_warning,raise_exception,was_symmetric)
  end function

  logical function canonical(x)result(ok)
    type(csr_matrix),intent(in)::x
    integer::i,k
    ok=.false.
    do i=1,x%n_rows
      do k=x%indptr(i)+1,x%indptr(i+1)-1
        if(x%indices(k)<=x%indices(k-1))return
      enddo
    enddo
    ok=.true.
  end function

  function sparse_binary(a,b,subtract)result(out)
    type(csr_matrix),intent(in)::a,b
    logical,intent(in)::subtract
    type(csr_matrix)::out
    integer,allocatable::next(:)
    real(dp),allocatable::left(:),right(:)
    integer::i,j,k,pa,pb,ea,eb,count,capacity,head,previous
    real(dp)::av,bv,value
    integer(int64)::bound
    bound=int(a%nnz(),int64)+b%nnz()
    call require(bound<int(huge(1),int64),'symmetry sparse result exceeds native index range')
    capacity=int(bound);count=0
    out%n_rows=a%n_rows;out%n_cols=a%n_cols
    allocate(out%indptr(a%n_rows+1),out%indices(capacity),out%data(capacity))
    out%indptr(1)=1
    if(canonical(a).and.canonical(b))then
      do i=1,a%n_rows
        pa=a%indptr(i);pb=b%indptr(i);ea=a%indptr(i+1);eb=b%indptr(i+1)
        do while(pa<ea.or.pb<eb)
          av=0;bv=0
          if(pa>=ea)then
            j=b%indices(pb);bv=b%data(pb);pb=pb+1
          else if(pb>=eb)then
            j=a%indices(pa);av=a%data(pa);pa=pa+1
          else if(a%indices(pa)<b%indices(pb))then
            j=a%indices(pa);av=a%data(pa);pa=pa+1
          else if(b%indices(pb)<a%indices(pa))then
            j=b%indices(pb);bv=b%data(pb);pb=pb+1
          else
            j=a%indices(pa);av=a%data(pa);bv=b%data(pb);pa=pa+1;pb=pb+1
          endif
          if(subtract)then
            value=av-bv
          else
            value=av+bv
          endif
          call store(j,value)
        enddo
        out%indptr(i+1)=count+1
      enddo
    else
      allocate(next(a%n_cols),left(a%n_cols),right(a%n_cols))
      next=-1;left=0;right=0
      do i=1,a%n_rows
        head=0
        do k=a%indptr(i),a%indptr(i+1)-1
          j=a%indices(k);left(j)=left(j)+a%data(k)
          if(next(j)==-1)then
            next(j)=head;head=j
          endif
        enddo
        do k=b%indptr(i),b%indptr(i+1)-1
          j=b%indices(k);right(j)=right(j)+b%data(k)
          if(next(j)==-1)then
            next(j)=head;head=j
          endif
        enddo
        do while(head/=0)
          if(subtract)then
            value=left(head)-right(head)
          else
            value=left(head)+right(head)
          endif
          call store(head,value)
          previous=head;head=next(head)
          next(previous)=-1;left(previous)=0;right(previous)=0
        enddo
        out%indptr(i+1)=count+1
      enddo
    endif
    out%indices=out%indices(:count);out%data=out%data(:count)
  contains
    subroutine store(column,v)
      integer,intent(in)::column
      real(dp),intent(in)::v
      if(v==0)return
      count=count+1;out%indices(count)=column;out%data(count)=v
    end subroutine
  end function

  function sparse_check(array,tol,symmetric)result(out)
    type(csr_matrix),intent(in)::array
    real(dp),intent(in)::tol
    logical,intent(out)::symmetric
    type(csr_matrix)::out,active,transposed,difference
    type(csc_matrix)::columns
    active=csr_active_prefix(array)
    call require(active%n_rows==active%n_cols,'check_symmetric requires a square matrix')
    columns=csc_from_csr(active)
    transposed%n_rows=columns%n_cols;transposed%n_cols=columns%n_rows
    transposed%indptr=columns%indptr;transposed%indices=columns%indices;transposed%data=columns%data
    difference=sparse_binary(active,transposed,.true.)
    symmetric=all(abs(difference%data)<tol)
    if(symmetric)then
      out=array
    else
      out=sparse_binary(active,transposed,.false.)
      out%data=.5_dp*out%data
    endif
  end function

  function symmetric_csr(array,tol,raise_warning,raise_exception,was_symmetric)result(out)
    type(csr_matrix),intent(in)::array
    real(dp),intent(in),optional::tol
    logical,intent(in),optional::raise_warning,raise_exception
    logical,intent(out),optional::was_symmetric
    type(csr_matrix)::out
    real(dp)::tolerance
    logical::symmetric
    type(ieee_status_type)::saved
    tolerance=1.e-10_dp;if(present(tol))tolerance=tol
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    out=sparse_check(array,tolerance,symmetric)
    call ieee_set_status(saved)
    call symmetry_action(symmetric,raise_warning,raise_exception,was_symmetric)
  end function

  function symmetric_csc(array,tol,raise_warning,raise_exception,was_symmetric)result(out)
    type(csc_matrix),intent(in)::array
    real(dp),intent(in),optional::tol
    logical,intent(in),optional::raise_warning,raise_exception
    logical,intent(out),optional::was_symmetric
    type(csc_matrix)::out
    type(csr_matrix)::rows,result
    real(dp)::tolerance
    logical::symmetric
    integer::active
    type(ieee_status_type)::saved
    call array%validate();active=array%nnz()
    rows%n_rows=array%n_cols;rows%n_cols=array%n_rows
    rows%indptr=array%indptr;rows%indices=array%indices(:active);rows%data=array%data(:active)
    tolerance=1.e-10_dp;if(present(tol))tolerance=tol
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    result=sparse_check(rows,tolerance,symmetric)
    if(symmetric)then
      out=array
    else
      out%n_rows=result%n_cols;out%n_cols=result%n_rows
      out%indptr=result%indptr;out%indices=result%indices;out%data=result%data
    endif
    call ieee_set_status(saved)
    call symmetry_action(symmetric,raise_warning,raise_exception,was_symmetric)
  end function
end module
