program reference_finiteness_driver
  use sklearn_common,only:dp
  use sklearn_finiteness,only:assert_all_finite
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix
  use,intrinsic::iso_fortran_env,only:real32
  implicit none
  integer::kind,rank,layout,allow,ios,dims(15),n,active
  real(dp),allocatable::re(:),im(:)
  type(csr_matrix)::x
  type(csc_matrix)::c
  do
    read(*,*,iostat=ios)kind,rank,layout,allow
    if(ios<0)exit
    if(ios/=0)error stop 'bad finiteness frame'
    read(*,*)dims
    n=product(dims)
    allocate(re(n),im(n))
    if(n>0)then
      read(*,*)re
      read(*,*)im
    endif
    select case(kind)
    case(1)
      call check_r64(re)
    case(2)
      call check_r32(real(re,real32))
    case(3)
      call check_c128(cmplx(re,im,dp))
    case(4)
      call check_c64(cmplx(real(re,real32),real(im,real32),real32))
    case(5)
      call assert_all_finite(int(re),allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
    case(6)
      call assert_all_finite(re/=0,allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
    case(7,8)
      active=n;if(layout==2)active=max(0,n-1)
      if(kind==7)then
        x%n_rows=1;x%n_cols=1;x%indptr=[1,active+1];x%indices=spread(1,1,n);x%data=re
        call assert_all_finite(x,allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
      else
        c%n_rows=1;c%n_cols=1;c%indptr=[1,active+1];c%indices=spread(1,1,n);c%data=re
        call assert_all_finite(c,allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
      endif
    case default
      error stop 'bad dtype'
    end select
    write(*,'(a)')'PASS'
    deallocate(re,im)
  enddo
contains
  subroutine check_r64(v)
    real(dp),intent(in)::v(:)
    real(dp),allocatable::s1(:),s2(:,:),s3(:,:,:)
    if(layout==1.and.rank>=1.and.rank<=3)then
      select case(rank)
      case(1)
        allocate(s1(2*dims(1)))
        s1(1::2)=v
        call assert_all_finite(s1(1::2),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(2)
        allocate(s2(2*dims(1),dims(2)))
        s2(1::2,:)=reshape(v,dims(:2))
        call assert_all_finite(s2(1::2,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(3)
        allocate(s3(2*dims(1),dims(2),dims(3)))
        s3(1::2,:,:)=reshape(v,dims(:3))
        call assert_all_finite(s3(1::2,:,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      end select
      return
    endif
    select case(rank)
    case(0)
      call assert_all_finite(v(1),allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
    case(1)
      call assert_all_finite(reshape(v,dims(:1)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(2)
      call assert_all_finite(reshape(v,dims(:2)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(3)
      call assert_all_finite(reshape(v,dims(:3)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(4)
      call assert_all_finite(reshape(v,dims(:4)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(5)
      call assert_all_finite(reshape(v,dims(:5)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(6)
      call assert_all_finite(reshape(v,dims(:6)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(7)
      call assert_all_finite(reshape(v,dims(:7)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(8)
      call assert_all_finite(reshape(v,dims(:8)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(9)
      call assert_all_finite(reshape(v,dims(:9)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(10)
      call assert_all_finite(reshape(v,dims(:10)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(11)
      call assert_all_finite(reshape(v,dims(:11)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(12)
      call assert_all_finite(reshape(v,dims(:12)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(13)
      call assert_all_finite(reshape(v,dims(:13)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(14)
      call assert_all_finite(reshape(v,dims(:14)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(15)
      call assert_all_finite(reshape(v,dims(:15)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case default
      error stop 'bad rank'
    end select
  end subroutine
  subroutine check_r32(v)
    real(real32),intent(in)::v(:)
    real(real32),allocatable::s1(:),s2(:,:),s3(:,:,:)
    if(layout==1.and.rank>=1.and.rank<=3)then
      select case(rank)
      case(1)
        allocate(s1(2*dims(1)))
        s1(1::2)=v
        call assert_all_finite(s1(1::2),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(2)
        allocate(s2(2*dims(1),dims(2)))
        s2(1::2,:)=reshape(v,dims(:2))
        call assert_all_finite(s2(1::2,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(3)
        allocate(s3(2*dims(1),dims(2),dims(3)))
        s3(1::2,:,:)=reshape(v,dims(:3))
        call assert_all_finite(s3(1::2,:,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      end select
      return
    endif
    select case(rank)
    case(0)
      call assert_all_finite(v(1),allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
    case(1)
      call assert_all_finite(reshape(v,dims(:1)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(2)
      call assert_all_finite(reshape(v,dims(:2)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(3)
      call assert_all_finite(reshape(v,dims(:3)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(4)
      call assert_all_finite(reshape(v,dims(:4)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(5)
      call assert_all_finite(reshape(v,dims(:5)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(6)
      call assert_all_finite(reshape(v,dims(:6)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(7)
      call assert_all_finite(reshape(v,dims(:7)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(8)
      call assert_all_finite(reshape(v,dims(:8)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(9)
      call assert_all_finite(reshape(v,dims(:9)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(10)
      call assert_all_finite(reshape(v,dims(:10)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(11)
      call assert_all_finite(reshape(v,dims(:11)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(12)
      call assert_all_finite(reshape(v,dims(:12)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(13)
      call assert_all_finite(reshape(v,dims(:13)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(14)
      call assert_all_finite(reshape(v,dims(:14)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(15)
      call assert_all_finite(reshape(v,dims(:15)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case default
      error stop 'bad rank'
    end select
  end subroutine
  subroutine check_c128(v)
    complex(dp),intent(in)::v(:)
    complex(dp),allocatable::s1(:),s2(:,:),s3(:,:,:)
    if(layout==1.and.rank>=1.and.rank<=3)then
      select case(rank)
      case(1)
        allocate(s1(2*dims(1)))
        s1(1::2)=v
        call assert_all_finite(s1(1::2),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(2)
        allocate(s2(2*dims(1),dims(2)))
        s2(1::2,:)=reshape(v,dims(:2))
        call assert_all_finite(s2(1::2,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(3)
        allocate(s3(2*dims(1),dims(2),dims(3)))
        s3(1::2,:,:)=reshape(v,dims(:3))
        call assert_all_finite(s3(1::2,:,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      end select
      return
    endif
    select case(rank)
    case(0)
      call assert_all_finite(v(1),allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
    case(1)
      call assert_all_finite(reshape(v,dims(:1)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(2)
      call assert_all_finite(reshape(v,dims(:2)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(3)
      call assert_all_finite(reshape(v,dims(:3)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(4)
      call assert_all_finite(reshape(v,dims(:4)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(5)
      call assert_all_finite(reshape(v,dims(:5)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(6)
      call assert_all_finite(reshape(v,dims(:6)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(7)
      call assert_all_finite(reshape(v,dims(:7)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(8)
      call assert_all_finite(reshape(v,dims(:8)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(9)
      call assert_all_finite(reshape(v,dims(:9)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(10)
      call assert_all_finite(reshape(v,dims(:10)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(11)
      call assert_all_finite(reshape(v,dims(:11)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(12)
      call assert_all_finite(reshape(v,dims(:12)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(13)
      call assert_all_finite(reshape(v,dims(:13)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(14)
      call assert_all_finite(reshape(v,dims(:14)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(15)
      call assert_all_finite(reshape(v,dims(:15)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case default
      error stop 'bad rank'
    end select
  end subroutine
  subroutine check_c64(v)
    complex(real32),intent(in)::v(:)
    complex(real32),allocatable::s1(:),s2(:,:),s3(:,:,:)
    if(layout==1.and.rank>=1.and.rank<=3)then
      select case(rank)
      case(1)
        allocate(s1(2*dims(1)))
        s1(1::2)=v
        call assert_all_finite(s1(1::2),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(2)
        allocate(s2(2*dims(1),dims(2)))
        s2(1::2,:)=reshape(v,dims(:2))
        call assert_all_finite(s2(1::2,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      case(3)
        allocate(s3(2*dims(1),dims(2),dims(3)))
        s3(1::2,:,:)=reshape(v,dims(:3))
        call assert_all_finite(s3(1::2,:,:),allow_nan=allow/=0, &
          estimator_name='DemoEstimator',input_name='X')
      end select
      return
    endif
    select case(rank)
    case(0)
      call assert_all_finite(v(1),allow_nan=allow/=0,estimator_name='DemoEstimator',input_name='X')
    case(1)
      call assert_all_finite(reshape(v,dims(:1)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(2)
      call assert_all_finite(reshape(v,dims(:2)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(3)
      call assert_all_finite(reshape(v,dims(:3)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(4)
      call assert_all_finite(reshape(v,dims(:4)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(5)
      call assert_all_finite(reshape(v,dims(:5)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(6)
      call assert_all_finite(reshape(v,dims(:6)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(7)
      call assert_all_finite(reshape(v,dims(:7)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(8)
      call assert_all_finite(reshape(v,dims(:8)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(9)
      call assert_all_finite(reshape(v,dims(:9)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(10)
      call assert_all_finite(reshape(v,dims(:10)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(11)
      call assert_all_finite(reshape(v,dims(:11)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(12)
      call assert_all_finite(reshape(v,dims(:12)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(13)
      call assert_all_finite(reshape(v,dims(:13)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(14)
      call assert_all_finite(reshape(v,dims(:14)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case(15)
      call assert_all_finite(reshape(v,dims(:15)),allow_nan=allow/=0, &
        estimator_name='DemoEstimator',input_name='X')
    case default
      error stop 'bad rank'
    end select
  end subroutine
end program
