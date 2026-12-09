! sklearn 1.6.1 utils/validation.py and _array_api.py (retained BSD).
! Full-rank native dispatch, owned error strings and IEEE isolation are MIT.
module sklearn_finiteness
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  use,intrinsic::iso_fortran_env,only:real32,int8,int16,int32,int64
  use,intrinsic::ieee_arithmetic,only:ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public::assert_all_finite
  interface assert_all_finite
    module procedure finite_real64
    module procedure finite_real32
    module procedure finite_complex128
    module procedure finite_complex64
    module procedure finite_int8
    module procedure finite_int16
    module procedure finite_int32
    module procedure finite_int64
    module procedure finite_logical
    module procedure finite_character
    module procedure finite_csr
    module procedure finite_csc
  end interface
contains
  subroutine finite_real64(array,allow_nan,estimator_name,input_name)
    real(dp),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    select rank(x=>array)
    rank(15)
      call rank15_real64(x,allow_nan,estimator_name,input_name)
    rank default
      call check_array(array,allow_nan,estimator_name,input_name)
    end select
  end subroutine
  subroutine rank15_real64(array,allow_nan,estimator_name,input_name)
    real(dp),intent(in)::array(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Typed flattening avoids a compiler rank-15 polymorphic subobject bug.
    call check_array(reshape(array,[size(array,kind=int64)]),allow_nan,estimator_name,input_name)
  end subroutine
  subroutine finite_real32(array,allow_nan,estimator_name,input_name)
    real(real32),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    select rank(x=>array)
    rank(15)
      call rank15_real32(x,allow_nan,estimator_name,input_name)
    rank default
      call check_array(array,allow_nan,estimator_name,input_name)
    end select
  end subroutine
  subroutine rank15_real32(array,allow_nan,estimator_name,input_name)
    real(real32),intent(in)::array(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Typed flattening avoids a compiler rank-15 polymorphic subobject bug.
    call check_array(reshape(array,[size(array,kind=int64)]),allow_nan,estimator_name,input_name)
  end subroutine
  subroutine finite_complex128(array,allow_nan,estimator_name,input_name)
    complex(dp),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    select rank(x=>array)
    rank(15)
      call rank15_complex128(x,allow_nan,estimator_name,input_name)
    rank default
      call check_array(array,allow_nan,estimator_name,input_name)
    end select
  end subroutine
  subroutine rank15_complex128(array,allow_nan,estimator_name,input_name)
    complex(dp),intent(in)::array(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Typed flattening avoids a compiler rank-15 polymorphic subobject bug.
    call check_array(reshape(array,[size(array,kind=int64)]),allow_nan,estimator_name,input_name)
  end subroutine
  subroutine finite_complex64(array,allow_nan,estimator_name,input_name)
    complex(real32),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    select rank(x=>array)
    rank(15)
      call rank15_complex64(x,allow_nan,estimator_name,input_name)
    rank default
      call check_array(array,allow_nan,estimator_name,input_name)
    end select
  end subroutine
  subroutine rank15_complex64(array,allow_nan,estimator_name,input_name)
    complex(real32),intent(in)::array(:,:,:,:,:,:,:,:,:,:,:,:,:,:,:)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Typed flattening avoids a compiler rank-15 polymorphic subobject bug.
    call check_array(reshape(array,[size(array,kind=int64)]),allow_nan,estimator_name,input_name)
  end subroutine
  subroutine finite_int8(array,allow_nan,estimator_name,input_name)
    integer(int8),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Non-floating dtypes are accepted without scanning, as in sklearn.
  end subroutine
  subroutine finite_int16(array,allow_nan,estimator_name,input_name)
    integer(int16),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Non-floating dtypes are accepted without scanning, as in sklearn.
  end subroutine
  subroutine finite_int32(array,allow_nan,estimator_name,input_name)
    integer(int32),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Non-floating dtypes are accepted without scanning, as in sklearn.
  end subroutine
  subroutine finite_int64(array,allow_nan,estimator_name,input_name)
    integer(int64),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Non-floating dtypes are accepted without scanning, as in sklearn.
  end subroutine
  subroutine finite_logical(array,allow_nan,estimator_name,input_name)
    logical,intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Non-floating dtypes are accepted without scanning, as in sklearn.
  end subroutine
  subroutine finite_character(array,allow_nan,estimator_name,input_name)
    character(*),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    ! Non-floating dtypes are accepted without scanning, as in sklearn.
  end subroutine
  subroutine finite_csr(array,allow_nan,estimator_name,input_name)
    type(csr_matrix),intent(in)::array
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    call require(allocated(array%data),'assert_all_finite requires allocated sparse data')
    call check_array(array%data,allow_nan,estimator_name,input_name)
  end subroutine
  subroutine finite_csc(array,allow_nan,estimator_name,input_name)
    type(csc_matrix),intent(in)::array
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    call require(allocated(array%data),'assert_all_finite requires allocated sparse data')
    call check_array(array%data,allow_nan,estimator_name,input_name)
  end subroutine
  subroutine check_array(array,allow_nan,estimator_name,input_name)
    class(*),intent(in)::array(..)
    logical,intent(in),optional::allow_nan
    character(*),intent(in),optional::estimator_name,input_name
    logical::allow
    integer::status
    character(10)::dtype
    character(:),allocatable::message,name
    type(ieee_status_type)::saved
    allow=.false.;if(present(allow_nan))allow=allow_nan
    status=0;dtype=''
    call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
    select rank(x=>array)
    rank(0)
      call visit(x)
    rank(1)
      call visit(x)
    rank(2)
      call visit(x)
    rank(3)
      call visit(x)
    rank(4)
      call visit(x)
    rank(5)
      call visit(x)
    rank(6)
      call visit(x)
    rank(7)
      call visit(x)
    rank(8)
      call visit(x)
    rank(9)
      call visit(x)
    rank(10)
      call visit(x)
    rank(11)
      call visit(x)
    rank(12)
      call visit(x)
    rank(13)
      call visit(x)
    rank(14)
      call visit(x)
    rank default
      call require(.false.,'assert_all_finite requires known array extents')
    end select
    call ieee_set_status(saved)
    if(status==0)return
    name='';if(present(input_name))name=trim(input_name)
    message='Input '
    if(len(name)>0)message=message//name//' '
    if(btest(status,0))then
      message=message//'contains NaN.'
      if(present(estimator_name))then
        if(len_trim(estimator_name)>0.and.name=='X')then
          message=message//new_line('a')//trim(estimator_name)//' does not accept missing values'// &
            ' encoded as NaN natively. For supervised learning, you might want'// &
            ' to consider sklearn.ensemble.HistGradientBoostingClassifier and'// &
            ' Regressor which accept missing values encoded as NaNs natively.'// &
            ' Alternatively, it is possible to preprocess the data, for'// &
            ' instance by using an imputer transformer in a pipeline or drop'// &
            ' samples with missing values. See'// &
            ' https://scikit-learn.org/stable/modules/impute.html'// &
            ' You can find a list of all estimators that handle NaN values'// &
            ' at the following page:'// &
            ' https://scikit-learn.org/stable/modules/impute.html'// &
            '#estimators-that-handle-nan-values'
        endif
      endif
    else
      message=message//"contains infinity or a value too large for dtype('"//trim(dtype)//"')."
    endif
    call require(.false.,message)
  contains
    impure elemental subroutine visit(value)
      class(*),intent(in)::value
      integer::code
      code=0
      select type(value)
      type is(real(dp))
        dtype='float64'
        if(ieee_is_nan(value))then
          code=1
        else if(.not.ieee_is_finite(value))then
          code=2
        endif
      type is(real(real32))
        dtype='float32'
        if(ieee_is_nan(value))then
          code=1
        else if(.not.ieee_is_finite(value))then
          code=2
        endif
      type is(complex(dp))
        dtype='complex128'
        if(ieee_is_nan(real(value,dp)).or.ieee_is_nan(aimag(value)))code=1
        if((.not.ieee_is_finite(real(value,dp)).and..not.ieee_is_nan(real(value,dp))).or. &
           (.not.ieee_is_finite(aimag(value)).and..not.ieee_is_nan(aimag(value))))code=ior(code,2)
      type is(complex(real32))
        dtype='complex64'
        if(ieee_is_nan(real(value,real32)).or.ieee_is_nan(aimag(value)))code=1
        if((.not.ieee_is_finite(real(value,real32)).and..not.ieee_is_nan(real(value,real32))).or. &
           (.not.ieee_is_finite(aimag(value)).and..not.ieee_is_nan(aimag(value))))code=ior(code,2)
      end select
      if(allow)code=ibclr(code,0)
      ! sklearn 1.6.1's public NumPy wrapper takes the elementwise fallback:
      ! any disallowed NaN takes priority over infinity, regardless of layout.
      status=ior(status,code)
    end subroutine
  end subroutine
end module
