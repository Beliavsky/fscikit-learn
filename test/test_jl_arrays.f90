program test_jl_arrays
 use sklearn_common,only:dp,require
 use sklearn_random_projection,only:johnson_lindenstrauss_min_dim,gaussian_random_projection
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 integer::u,c,cases,kind,mode,n(4,6),groups=0
 integer(int64)::n64(4,6),expected(4,6),actual(4,6)
 real(dp)::nr(4,6),eps(4,6)
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  call require(johnson_lindenstrauss_min_dim(100)==3947_int64,'default JL epsilon')
  call require(johnson_lindenstrauss_min_dim(100,.5_dp)==221_int64,'scalar JL compatibility')
  print *,'JL arrays native passed';stop
 end if
 select case(trim(arg))
 case('zero_n','negative_n','zero_eps','one_eps','negative_eps','overflow','nonfinite','auto_overflow')
  call guard(trim(arg));error stop 'JL guard accepted'
 end select
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)kind,mode
  select case(kind)
  case(0);read(u,*)n
  case(1);read(u,*)n64
  case(2);read(u,*)nr
  end select
  read(u,*)eps;read(u,*)expected
  select case(kind)
  case(0)
   select case(mode)
   case(0);actual=johnson_lindenstrauss_min_dim(n)
   case(1);actual=johnson_lindenstrauss_min_dim(n,eps(1,1))
   case(2);actual=johnson_lindenstrauss_min_dim(n,eps)
   case(3);actual=johnson_lindenstrauss_min_dim(n(1,1),eps)
   end select
   call check(actual)
   if(mode==2)then
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(n,[24]),reshape(eps,[24])),[4,6]))
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(n,[2,3,4]),reshape(eps,[2,3,4])),[4,6]))
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(n,[24,1,1,1,1,1,1,1,1,1,1,1,1,1,1]), &
      reshape(eps,[24,1,1,1,1,1,1,1,1,1,1,1,1,1,1])),[4,6]))
   end if
  case(1)
   select case(mode)
   case(0);actual=johnson_lindenstrauss_min_dim(n64)
   case(1);actual=johnson_lindenstrauss_min_dim(n64,eps(1,1))
   case(2);actual=johnson_lindenstrauss_min_dim(n64,eps)
   case(3);actual=johnson_lindenstrauss_min_dim(n64(1,1),eps)
   end select
   call check(actual)
   if(mode==2)then
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(n64,[24]),reshape(eps,[24])),[4,6]))
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(n64,[2,3,4]),reshape(eps,[2,3,4])),[4,6]))
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(n64,[24,1,1,1,1,1,1,1,1,1,1,1,1,1,1]), &
      reshape(eps,[24,1,1,1,1,1,1,1,1,1,1,1,1,1,1])),[4,6]))
   end if
  case(2)
   select case(mode)
   case(0);actual=johnson_lindenstrauss_min_dim(nr)
   case(1);actual=johnson_lindenstrauss_min_dim(nr,eps(1,1))
   case(2);actual=johnson_lindenstrauss_min_dim(nr,eps)
   case(3);actual=johnson_lindenstrauss_min_dim(nr(1,1),eps)
   end select
   call check(actual)
   if(mode==2)then
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(nr,[24]),reshape(eps,[24])),[4,6]))
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(nr,[2,3,4]),reshape(eps,[2,3,4])),[4,6]))
    call check(reshape(johnson_lindenstrauss_min_dim(reshape(nr,[24,1,1,1,1,1,1,1,1,1,1,1,1,1,1]), &
      reshape(eps,[24,1,1,1,1,1,1,1,1,1,1,1,1,1,1])),[4,6]))
   end if
  end select
 end do
 close(u);print *,'JL arrays Source passed',cases,groups
contains
 subroutine check(values)
  integer(int64),intent(in)::values(:,:)
  call require(all(values==expected),'JL Source integer mismatch');groups=groups+1
 end subroutine
 subroutine guard(action)
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  character(*),intent(in)::action
  integer::samples(2)
  integer(int64)::bounds(2)
  real(dp)::tolerances(2),a(2,2)
  type(gaussian_random_projection)::projection
  samples=[2,10];tolerances=.1_dp
  select case(action)
  case('zero_n');samples(2)=0
  case('negative_n');samples(2)=-1
  case('zero_eps');tolerances(2)=0
  case('one_eps');tolerances(2)=1
  case('negative_eps');tolerances(2)=-.1_dp
  case('overflow');tolerances(2)=1e-12_dp
  case('nonfinite');tolerances(2)=ieee_value(0._dp,ieee_quiet_nan)
  case('auto_overflow')
   projection%eps=1e-6_dp;a=1;call projection%fit(a);return
  end select
  bounds=johnson_lindenstrauss_min_dim(samples,tolerances)
 end subroutine
end program
