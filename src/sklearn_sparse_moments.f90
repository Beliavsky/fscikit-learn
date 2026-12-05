! Sparse moments: sklearn 1.6.1 utils/sparsefuncs.py and sparsefuncs_fast.pyx.
! Retained BSD-3-Clause terms: LICENSES/scikit-learn-COPYING.
! CSR axis adapters, implicit uniform weights and IEEE isolation are MIT.
module sklearn_sparse_moments
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  use sklearn_ieee_math,only:ieee_difference,ieee_product,ieee_quotient
  use sklearn_boosting_loss,only:boosting_sum
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::mean_variance_axis,incr_mean_variance_axis
  interface mean_variance_axis
    module procedure mean_variance_axis,csc_mean_variance_axis
  end interface
  interface incr_mean_variance_axis
    module procedure incremental_vector_weights,incremental_scalar_weights
    module procedure csc_incremental_vector_weights,csc_incremental_scalar_weights
  end interface
contains
  function csc_transpose_prefix(x,axis)result(transposed)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::axis
    type(csr_matrix)::transposed
    integer::active
    call x%validate()
    call require(axis==0.or.axis==1,'sparse moments axis must be zero or one')
    ! CSC axis 0 uses the same stored traversal as CSR axis 1 on X.T;
    ! CSC axis 1 similarly maps to CSR axis 0. No sorting/coalescing occurs.
    active=x%nnz();transposed%n_rows=x%n_cols;transposed%n_cols=x%n_rows
    transposed%indptr=x%indptr;transposed%indices=x%indices(:active);transposed%data=x%data(:active)
  end function
  subroutine csc_mean_variance_axis(x,axis,means,variances,weights,sum_weights)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),allocatable,intent(out)::means(:),variances(:)
    real(dp),optional,intent(in)::weights(:)
    real(dp),allocatable,optional,intent(out)::sum_weights(:)
    type(csr_matrix)::transposed
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    transposed=csc_transpose_prefix(x,axis)
    call mean_variance_axis(transposed,1-axis,means,variances,weights,sum_weights)
    call ieee_set_status(status)
  end subroutine
  subroutine csc_incremental_vector_weights(x,axis,last_mean,last_var,last_n,means,variances,n,weights)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),intent(inout)::last_mean(:),last_var(:)
    class(*),intent(in)::last_n(..)
    real(dp),allocatable,intent(out)::means(:),variances(:),n(:)
    real(dp),optional,intent(in)::weights(:)
    type(csr_matrix)::transposed
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    transposed=csc_transpose_prefix(x,axis)
    call incremental(transposed,1-axis,last_mean,last_var,last_n,means,variances,n,weights)
    call ieee_set_status(status)
  end subroutine
  subroutine csc_incremental_scalar_weights(x,axis,last_mean,last_var,last_n,means,variances,n,weights)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),intent(inout)::last_mean(:),last_var(:)
    class(*),intent(in)::last_n(..)
    real(dp),allocatable,intent(out)::means(:),variances(:),n(:)
    real(dp),intent(in)::weights
    type(csr_matrix)::transposed
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    transposed=csc_transpose_prefix(x,axis)
    call incremental(transposed,1-axis,last_mean,last_var,last_n,means,variances,n,uniform=weights)
    call ieee_set_status(status)
  end subroutine
  real(dp) function add(a,b)result(y)
    real(dp),intent(in)::a,b
    y=ieee_difference(a,-b)
  end function
  recursive real(dp) function uniform_sum(n,value)result(y)
    integer,intent(in)::n
    real(dp),intent(in)::value
    real(dp)::values(128),left
    integer::split
    if(n<=128)then
      values(:n)=value;y=boosting_sum(values(:n))
    else
      split=n/2;split=split-modulo(split,8)
      left=uniform_sum(split,value)
      if(split==n-split)then
        y=add(left,left)
      else
        y=add(left,uniform_sum(n-split,value))
      end if
    end if
  end function
  real(dp) function weight_sum(w)result(total)
    real(dp),intent(in)::w(:)
    integer::first,last
    ! NumPy's default reduction buffer groups pairwise sums in 8192 values.
    total=0
    do first=1,size(w),8192
      last=first+min(8192,size(w)-first+1)-1
      total=add(total,boosting_sum(w(first:last)))
    end do
  end function
  real(dp) function uniform_weight_sum(n,value)result(total)
    integer,intent(in)::n
    real(dp),intent(in)::value
    real(dp)::part
    integer::i
    total=0;part=uniform_sum(min(n,8192),value)
    do i=1,n/8192
      total=add(total,part)
    end do
    if(modulo(n,8192)>0)total=add(total,uniform_sum(modulo(n,8192),value))
  end function
  subroutine shape_controls(x,axis,reduced,retained)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::axis
    integer,intent(out)::reduced,retained
    call x%validate()
    call require(axis==0.or.axis==1,'sparse moments axis must be zero or one')
    reduced=x%n_rows;retained=x%n_cols
    if(axis==1)then
      reduced=x%n_cols;retained=x%n_rows
    end if
    call require(retained<huge(0),'sparse moments output exceeds native index range')
  end subroutine
  subroutine batch(x,axis,w,mean,var,n,uniform)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),optional,intent(in)::w(:),uniform
    real(dp),allocatable,intent(out)::mean(:),var(:),n(:)
    real(dp),allocatable::nz_weight(:),correction(:)
    integer(int64),allocatable::counts(:),nz_counts(:)
    real(dp)::weight,unit,total,diff,missing
    integer::reduced,retained,i,k,j,wi,weight_count
    call shape_controls(x,axis,reduced,retained)
    unit=1;if(present(uniform))unit=uniform
    weight_count=reduced
    if(present(w))then
      ! The Source batch wrapper sums all provided weights, even surplus ones.
      ! Short buffers can cause unchecked Cython reads; reject natively.
      call require(size(w)>=reduced,'sparse moments weight buffer is too short')
      weight_count=size(w);total=weight_sum(w)
    else
      if(unit==1)then
        total=real(reduced,dp)
      else
        total=uniform_weight_sum(reduced,unit)
      end if
    end if
    allocate(mean(retained),var(retained),n(retained),nz_weight(retained),correction(retained))
    allocate(counts(retained),nz_counts(retained))
    mean=0;var=0;n=total;nz_weight=0;correction=0;counts=int(weight_count,int64);nz_counts=0
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        j=x%indices(k);wi=i
        if(axis==1)then
          wi=j;j=i
        end if
        weight=unit;if(present(w))weight=w(wi)
        if(ieee_is_nan(x%data(k)))then
          n(j)=ieee_difference(n(j),weight);counts(j)=counts(j)-1
        else
          mean(j)=add(mean(j),ieee_product(x%data(k),weight))
          nz_weight(j)=add(nz_weight(j),weight);nz_counts(j)=nz_counts(j)+1
        end if
      end do
    end do
    do j=1,retained
      mean(j)=ieee_quotient(mean(j),n(j))
    end do
    do i=1,x%n_rows
      do k=x%indptr(i),x%indptr(i+1)-1
        if(ieee_is_nan(x%data(k)))cycle
        j=x%indices(k);wi=i
        if(axis==1)then
          wi=j;j=i
        end if
        weight=unit;if(present(w))weight=w(wi)
        diff=ieee_difference(x%data(k),mean(j))
        correction(j)=add(correction(j),ieee_product(diff,weight))
        var(j)=add(var(j),ieee_product(ieee_product(diff,diff),weight))
      end do
    end do
    do j=1,retained
      missing=ieee_difference(n(j),nz_weight(j))
      if(counts(j)/=nz_counts(j))correction(j)=ieee_difference(correction(j),ieee_product(missing,mean(j)))
      correction(j)=ieee_quotient(ieee_product(correction(j),correction(j)),n(j))
      if(counts(j)/=nz_counts(j))var(j)=add(var(j),ieee_product(missing,ieee_product(mean(j),mean(j))))
      var(j)=ieee_quotient(ieee_difference(var(j),correction(j)),n(j))
    end do
  end subroutine
  subroutine mean_variance_axis(x,axis,means,variances,weights,sum_weights)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),allocatable,intent(out)::means(:),variances(:)
    real(dp),optional,intent(in)::weights(:)
    real(dp),allocatable,optional,intent(out)::sum_weights(:)
    real(dp),allocatable::n(:)
    type(ieee_status_type)::status
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    call batch(x,axis,weights,means,variances,n)
    if(present(sum_weights))call move_alloc(n,sum_weights)
    call ieee_set_status(status)
  end subroutine
  subroutine count_vector(last_n,n)
    class(*),intent(in)::last_n(..)
    real(dp),intent(out)::n(:)
    select rank(last_n)
    rank(0)
      select type(last_n)
      type is(real(dp));n=last_n
      type is(real(real32));n=real(last_n,dp)
      type is(integer);n=real(last_n,dp)
      type is(integer(int64));n=real(last_n,dp)
      type is(integer(int8));n=real(last_n,dp)
      type is(integer(int16));n=real(last_n,dp)
      type is(logical);n=real(merge(1,0,last_n),dp)
      class default;call require(.false.,'unsupported sparse moments last_n dtype')
      end select
    rank(1)
      call require(size(last_n)==1.or.size(last_n)==size(n),'sparse moments last_n length mismatch')
      select type(last_n)
      type is(real(dp));if(size(last_n)==1)then
        n=last_n(1)
      else
        n=last_n
      end if
      type is(real(real32));if(size(last_n)==1)then
        n=real(last_n(1),dp)
      else
        n=real(last_n,dp)
      end if
      type is(integer);if(size(last_n)==1)then
        n=real(last_n(1),dp)
      else
        n=real(last_n,dp)
      end if
      type is(integer(int64));if(size(last_n)==1)then
        n=real(last_n(1),dp)
      else
        n=real(last_n,dp)
      end if
      type is(integer(int8));if(size(last_n)==1)then
        n=real(last_n(1),dp)
      else
        n=real(last_n,dp)
      end if
      type is(integer(int16));if(size(last_n)==1)then
        n=real(last_n(1),dp)
      else
        n=real(last_n,dp)
      end if
      type is(logical);if(size(last_n)==1)then
        n=real(merge(1,0,last_n(1)),dp)
      else
        n=real(merge(1,0,last_n),dp)
      end if
      class default;call require(.false.,'unsupported sparse moments last_n dtype')
      end select
    rank default;call require(.false.,'sparse moments last_n must be scalar or vector')
    end select
  end subroutine
  subroutine incremental(x,axis,last_mean,last_var,last_n,means,variances,n,weights,uniform)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),intent(inout)::last_mean(:),last_var(:)
    class(*),intent(in)::last_n(..)
    real(dp),allocatable,intent(out)::means(:),variances(:),n(:)
    real(dp),optional,intent(in)::weights(:),uniform
    real(dp),allocatable::old_n(:),new_mean(:),new_var(:),new_n(:)
    real(dp)::ratio,temp,a,b,weight_total
    integer::reduced,retained,j
    type(ieee_status_type)::status
    call shape_controls(x,axis,reduced,retained)
    call require(size(last_mean)==retained.and.size(last_var)==retained,'sparse moments last statistics length mismatch')
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    allocate(old_n(retained));call count_vector(last_n,old_n)
    if(present(weights))then
      call require(size(weights)>0,'incremental sparse moments weights must not be empty')
      call require(size(weights)==reduced,'incremental sparse moments weights length mismatch')
      call require(all(ieee_is_finite(weights)),'incremental sparse moments weights must be finite')
    end if
    if(present(uniform))call require(reduced==0.or.ieee_is_finite(uniform), &
      'incremental sparse moments weights must be finite')
    ! Cython converts the incremental total to uint64 before the batch kernel,
    ! even though that parameter is otherwise unused by the current kernel.
    ! The Python-to-uint64 conversion first truncates toward zero.
    weight_total=real(reduced,dp)
    if(present(weights))weight_total=weight_sum(weights)
    if(present(uniform))weight_total=uniform_weight_sum(reduced,uniform)
    call require(ieee_is_finite(weight_total),'incremental sparse moments weights total exceeds uint64')
    call require(weight_total> -1._dp.and.weight_total<18446744073709551616._dp, &
      'incremental sparse moments weights total exceeds uint64')
    call batch(x,axis,weights,new_mean,new_var,new_n,uniform)
    if(.not.any(old_n>0))then
      call move_alloc(new_mean,means);call move_alloc(new_var,variances);call move_alloc(new_n,n)
    else
      allocate(means(retained),variances(retained),n(retained))
      do j=1,retained
        n(j)=add(old_n(j),new_n(j))
        if(new_n(j)>0)then
          ratio=ieee_quotient(old_n(j),new_n(j))
          ! Preserve Source's visible unnormalization of the previous arrays.
          last_mean(j)=ieee_product(last_mean(j),old_n(j));last_var(j)=ieee_product(last_var(j),old_n(j))
          a=ieee_product(new_mean(j),new_n(j));b=ieee_product(new_var(j),new_n(j))
          temp=ieee_difference(ieee_quotient(last_mean(j),ratio),a)
          temp=ieee_product(ieee_quotient(ratio,n(j)),ieee_product(temp,temp))
          variances(j)=ieee_quotient(add(add(last_var(j),b),temp),n(j))
          means(j)=ieee_quotient(add(last_mean(j),a),n(j))
        else
          means(j)=last_mean(j);variances(j)=last_var(j);n(j)=old_n(j)
        end if
      end do
    end if
    call ieee_set_status(status)
  end subroutine
  subroutine incremental_vector_weights(x,axis,last_mean,last_var,last_n,means,variances,n,weights)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),intent(inout)::last_mean(:),last_var(:)
    class(*),intent(in)::last_n(..)
    real(dp),allocatable,intent(out)::means(:),variances(:),n(:)
    real(dp),optional,intent(in)::weights(:)
    call incremental(x,axis,last_mean,last_var,last_n,means,variances,n,weights)
  end subroutine
  subroutine incremental_scalar_weights(x,axis,last_mean,last_var,last_n,means,variances,n,weights)
    type(csr_matrix),intent(in)::x
    integer,intent(in)::axis
    real(dp),intent(inout)::last_mean(:),last_var(:)
    class(*),intent(in)::last_n(..)
    real(dp),allocatable,intent(out)::means(:),variances(:),n(:)
    real(dp),intent(in)::weights
    call incremental(x,axis,last_mean,last_var,last_n,means,variances,n,uniform=weights)
  end subroutine
end module
