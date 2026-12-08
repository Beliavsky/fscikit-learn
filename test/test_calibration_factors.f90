program test_calibration_factors
 use sklearn_common,only:dp,require
 use lbfgsb_linpack_module,only:dpotrf_upper
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_get_status,ieee_set_status, &
   ieee_set_halting_mode,ieee_all,ieee_status_type
 implicit none
 real(dp),allocatable::a(:,:),original(:,:),expected(:,:)
 integer::n,pad,wanted,exact,info,c,cases,u,i,j,rows
 character(512)::arg
 type(ieee_status_type)::status
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  allocate(a(2,2));a=0;a(1,1)=4;a(1,2)=2;a(2,2)=5
  call dpotrf_upper(a,2,2,info)
  call require(info==0.and.a(1,1)==2.and.a(1,2)==1.and.a(2,2)==2,'upper factor smoke')
  call dpotrf_upper(a,2,-1,info);call require(info==-2,'negative factor order')
  call dpotrf_upper(a,1,2,info);call require(info==-4,'factor leading dimension')
  call dpotrf_upper(a,2,0,info);call require(info==0,'empty factor quick return')
  print *,'calibration factors native passed';stop
 end if
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)n,pad,wanted,exact;rows=n+pad
  if(allocated(a))deallocate(a,original,expected)
  allocate(a(rows,n),expected(n,n));a=12345.25_dp
  read(u,*)a(:n,:);read(u,*)expected;original=a
  call dpotrf_upper(a,rows,n,info)
  call require(info==wanted,'upper factor Source info')
  call require(all(a(n+1:,:)==original(n+1:,:)),'upper factor padding')
  do j=1,n
   do i=j+1,n
    call require(transfer(a(i,j),0_int64)==transfer(original(i,j),0_int64),'factor lower preserved')
   end do
   do i=1,j
    if(exact==1)then
     call require(transfer(a(i,j),0_int64)==transfer(expected(i,j),0_int64),'captured factor exact')
    else if(ieee_is_nan(expected(i,j)))then
     call require(ieee_is_nan(a(i,j)),'factor NaN diagnostic')
    else
     call require(abs(a(i,j)-expected(i,j))<=3e-13_dp*max(1._dp,abs(expected(i,j))),'upper factor Source value')
    end if
   end do
  end do
 end do
 close(u);call ieee_set_status(status)
 print *,'calibration factors Source passed',cases
end program
