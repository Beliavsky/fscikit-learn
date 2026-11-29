! count_nonzero: sklearn 1.6.1 utils/sparsefuncs.py (BSD-3-Clause).
! Native owned polymorphic outputs, modular arithmetic and IEEE adapters: MIT.
module sklearn_sparse_counts
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_count_dot,only:count_dot_real,count_dot_complex,count_complex_product
  use,intrinsic::iso_fortran_env,only:int8,int16,int64,real32
  use,intrinsic::iso_c_binding,only:c_loc,c_intptr_t
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::count_nonzero
  interface count_nonzero
    module procedure total_count,axis_count
  end interface
contains
  integer function weight_tag(w)result(tag)
    class(*),intent(in)::w(:)
    select type(w)
    type is(real(dp));tag=0
    type is(real(real32));tag=0
    type is(integer);tag=1
    type is(integer(int64));tag=2
    type is(logical);tag=1
    type is(integer(int8));tag=1
    type is(integer(int16));tag=1
    type is(complex(dp));tag=3
    type is(complex(real32));tag=3
    class default;tag=-1;call require(.false.,'unsupported count sample_weight dtype')
    end select
  end function
  elemental real(dp) function as_real(w)result(y)
    class(*),intent(in)::w
    select type(w)
    type is(real(dp));y=w
    type is(real(real32));y=real(w,dp)
    type is(integer);y=real(w,dp)
    type is(integer(int64));y=real(w,dp)
    type is(logical);y=real(merge(1,0,w),dp)
    type is(integer(int8));y=real(w,dp)
    type is(integer(int16));y=real(w,dp)
    class default;y=0
    end select
  end function
  elemental integer(int64) function as_integer(w)result(y)
    class(*),intent(in)::w
    select type(w)
    type is(integer);y=int(w,int64)
    type is(integer(int64));y=w
    type is(logical);y=int(merge(1,0,w),int64)
    type is(integer(int8));y=int(w,int64)
    type is(integer(int16));y=int(w,int64)
    class default;y=0
    end select
  end function
  elemental complex(dp) function as_complex(w)result(y)
    class(*),intent(in)::w
    select type(w)
    type is(complex(dp));y=w
    type is(complex(real32));y=cmplx(w,kind=dp)
    class default;y=cmplx(0._dp,0._dp,kind=dp)
    end select
  end function
  logical function positive_stride(w)result(nonunit)
    class(*),target,intent(in)::w(:)
    integer(c_intptr_t)::a,b
    nonunit=.false.
    if(size(w)<2.or.is_contiguous(w))return
    select type(w)
    type is(real(dp))
      a=transfer(c_loc(w(1)),a);b=transfer(c_loc(w(2)),b);nonunit=b>a
    type is(complex(dp))
      a=transfer(c_loc(w(1)),a);b=transfer(c_loc(w(2)),b);nonunit=b>a
    end select
  end function
  elemental integer(int64) function add_bits(a,b,width)result(y)
    integer(int64),intent(in)::a,b
    integer,intent(in)::width
    integer(int64)::total,carry
    integer::i,bits
    y=0;carry=0
    do i=0,(width-1)/16
      bits=min(16,width-16*i);total=ibits(a,16*i,bits)+ibits(b,16*i,bits)+carry
      y=ior(y,shiftl(ibits(total,0,bits),16*i));carry=shiftr(total,bits)
    end do
    if(width<64)then
      if(btest(y,width-1))y=y-shiftl(1_int64,width)
    end if
  end function
  elemental integer(int64) function multiply_bits(a,b,width)result(y)
    integer(int64),intent(in)::a,b
    integer,intent(in)::width
    integer(int64)::total,carry
    integer::i,j,bits
    y=0;carry=0
    do i=0,(width-1)/16
      total=carry
      do j=0,i
        total=total+ibits(a,16*j,16)*ibits(b,16*(i-j),16)
      end do
      bits=min(16,width-16*i);y=ior(y,shiftl(ibits(total,0,bits),16*i));carry=shiftr(total,bits)
    end do
    if(width<64)then
      if(btest(y,width-1))y=y-shiftl(1_int64,width)
    end if
  end function
  subroutine total_count(x,out,sample_weight,blas_threads)
    type(csr_matrix),intent(in)::x
    class(*),allocatable,intent(out)::out
    class(*),optional,target,intent(in)::sample_weight(:)
    integer,optional,intent(in)::blas_threads
    integer,allocatable::rows(:)
    type(ieee_status_type)::status
    integer::tag,nth,width,i
    integer(int64)::value
    call x%validate();nth=8;if(present(blas_threads))nth=blas_threads
    call require(nth>=1.and.nth<=64,'count reference BLAS threads must be one to 64')
    if(.not.present(sample_weight))then
      allocate(out,source=int(x%nnz(),int64));return
    end if
    call require(size(sample_weight)==x%n_rows,'count sample_weight length mismatch')
    tag=weight_tag(sample_weight);rows=x%indptr(2:)-x%indptr(:x%n_rows)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    select case(tag)
    case(0)
      allocate(out,source=count_dot_real(real(rows,dp),as_real(sample_weight),nth,positive_stride(sample_weight)))
    case(1,2)
      width=32;if(tag==2)width=64
      value=0
      do i=1,x%n_rows
        value=add_bits(value,multiply_bits(int(rows(i),int64),as_integer(sample_weight(i)),width),width)
      end do
      if(tag==1)then
        allocate(out,source=int(value))
      else
        allocate(out,source=value)
      end if
    case(3)
      allocate(out,source=count_dot_complex(real(rows,dp),as_complex(sample_weight),nth,positive_stride(sample_weight)))
    end select
    call ieee_set_status(status)
  end subroutine
  subroutine axis_count(x,out,axis,sample_weight)
    type(csr_matrix),intent(in)::x
    class(*),allocatable,intent(out)::out(:)
    integer,intent(in)::axis
    class(*),optional,intent(in)::sample_weight(:)
    type(ieee_status_type)::status
    integer::along,tag,retained,i,k,j,count,width,wi,ri
    integer(int64)::value
    real(dp)::weight
    call x%validate();along=axis;if(along<0)along=along+2
    call require(along==0.or.along==1,'count axis must be zero or one')
    retained=x%n_cols;if(along==1)retained=x%n_rows
    call require(retained<huge(0),'count output exceeds native index range')
    if(.not.present(sample_weight))then
      allocate(integer(int64)::out(retained))
      select type(out)
      type is(integer(int64))
        out=0
        if(along==1)then
          out=int(x%indptr(2:)-x%indptr(:x%n_rows),int64)
        else
          do k=1,x%nnz()
            j=x%indices(k);out(j)=out(j)+1
          end do
        end if
      end select
      return
    end if
    if(along==1)then
      call require(size(sample_weight)==x%n_rows.or.size(sample_weight)==1.or.x%n_rows==1, &
        'count sample_weight length mismatch')
      if(x%n_rows==1)retained=size(sample_weight)
      call require(retained<huge(0),'count output exceeds native index range')
    else
      call require(size(sample_weight)==x%n_rows.or.(x%n_rows==1.and.x%nnz()==0), &
        'count sample_weight length mismatch')
      if(x%nnz()==0)then
        allocate(integer(int64)::out(retained));select type(out)
        type is(integer(int64));out=0
        end select
        return
      end if
    end if
    tag=weight_tag(sample_weight)
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    if(along==0)then
      call require(tag/=3,'complex sample_weight cannot cast to bincount float64')
      allocate(real(dp)::out(retained));select type(out)
      type is(real(dp))
        out=0
        do i=1,x%n_rows
          weight=as_real(sample_weight(i))
          do k=x%indptr(i),x%indptr(i+1)-1
            j=x%indices(k);out(j)=out(j)+weight
          end do
        end do
      end select
    else
      select case(tag)
      case(0);allocate(real(dp)::out(retained))
      case(1);allocate(integer::out(retained))
      case(2);allocate(integer(int64)::out(retained))
      case(3);allocate(complex(dp)::out(retained))
      end select
      width=32;if(tag==2)width=64
      do i=1,retained
        wi=i;if(size(sample_weight)==1)wi=1
        ri=i;if(x%n_rows==1)ri=1
        count=x%indptr(ri+1)-x%indptr(ri)
        select type(out)
        type is(real(dp));out(i)=real(count,dp)*as_real(sample_weight(wi))
        type is(integer)
          value=multiply_bits(int(count,int64),as_integer(sample_weight(wi)),width);out(i)=int(value)
        type is(integer(int64));out(i)=multiply_bits(int(count,int64),as_integer(sample_weight(wi)),width)
        type is(complex(dp));out(i)=count_complex_product(real(count,dp),as_complex(sample_weight(wi)))
        end select
      end do
    end if
    call ieee_set_status(status)
  end subroutine
end module
