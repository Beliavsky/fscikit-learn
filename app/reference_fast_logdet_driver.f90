program reference_fast_logdet_driver
  use sklearn_determinant,only:fast_logdet
  use sklearn_logdet_core,only:factor_logdet
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_negative_inf
  implicit none
  real(dp),allocatable::a(:,:),lu(:,:),copy(:,:)
  integer,allocatable::pivots(:)
  real(dp)::value,ld,from_core
  integer::cases,index,n,m,info,sign_det
  character(32)::arg
  call get_command_argument(1,arg)
  select case(trim(arg))
  case('rectangular');allocate(a(2,3));a=1;value=fast_logdet(a);error stop 'rectangular input accepted'
  case('empty_rectangle');allocate(a(0,1));value=fast_logdet(a);error stop 'empty rectangle accepted'
  end select
  read(*,*)cases
  do index=1,cases
    read(*,*)n,m;allocate(a(n,m));if(size(a)>0)read(*,*)a
    copy=a;value=fast_logdet(a);call factor_logdet(a,lu,pivots,info,sign_det,ld)
    from_core=ld;if(sign_det<=0)from_core=ieee_value(0._dp,ieee_negative_inf)
    if(ieee_is_nan(value))then
      call require(ieee_is_nan(from_core),'public/core NaN mismatch')
    else
      call require(value==from_core,'public/core logdet mismatch')
    end if
    print *,'case',index,n,info,sign_det
    print '(2(es25.16e3,1x))',value,ld
    print *,pivots
    if(size(lu)>0)print '(*(es25.16e3,1x))',lu
    if(size(a)>0)print '(*(es25.16e3,1x))',a
    deallocate(a,lu,pivots,copy)
  end do
end program
