program test_batch_triangular
 use sklearn_common,only:dp,require
 use lbfgsb_linpack_module,only:dtrsm_upper_transpose
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 real(dp),allocatable::a(:,:),b(:,:),before(:,:),original(:,:),expected(:,:)
 integer::n,nrhs,pad,info,wanted,exact,c,cases,u,groups=0
 character(512)::arg
 call get_command_argument(1,arg)
 if(len_trim(arg)==0)then
  allocate(a(2,2),b(2,2));a=0;a(1,1)=2;a(2,2)=4;b=8
  call dtrsm_upper_transpose(2,2,a,2,b,2,info)
  call require(info==0.and.all(b(1,:)==4).and.all(b(2,:)==2),'batch triangular smoke')
  call dtrsm_upper_transpose(-1,2,a,2,b,2,info);call require(info==-4,'negative N info')
  call dtrsm_upper_transpose(2,-1,a,2,b,2,info);call require(info==-5,'negative NRHS info')
  call dtrsm_upper_transpose(2,2,a,1,b,2,info);call require(info==-7,'LDA info')
  call dtrsm_upper_transpose(2,2,a,2,b,1,info);call require(info==-9,'LDB info')
  call dtrsm_upper_transpose(0,2,a,2,b,2,info);call require(info==0,'empty triangle quick return')
  call dtrsm_upper_transpose(2,0,a,2,b,2,info);call require(info==0,'empty RHS quick return')
  print *,'batch triangular native passed';stop
 end if
 open(newunit=u,file=trim(arg),status='old');read(u,*)cases
 do c=1,cases
  read(u,*)n,nrhs,pad,wanted,exact
  if(allocated(a))deallocate(a,b,before,original,expected)
  allocate(a(n+pad,n),b(n+pad,nrhs),expected(n,nrhs))
  a=12345.25_dp;b=12345.25_dp;read(u,*)a(:n,:);read(u,*)b(:n,:);read(u,*)expected
  before=b;original=a
  call dtrsm_upper_transpose(n,nrhs,a,n+pad,b,n+pad,info)
  call require(info==wanted,'DTRTRS info parity')
  call require(all(transfer(a,[0_int64],size(a))==transfer(original,[0_int64],size(original))),'triangle input preserved')
  call require(all(b(n+1:,:)==before(n+1:,:)),'RHS padding preserved')
  if(info/=0)call require(all(b==before),'singular RHS preserved')
  if(exact==1)then
   call require(all(transfer(b(:n,:),[0_int64],size(expected))==transfer(expected,[0_int64],size(expected))), &
     'captured batched solve exact rounding')
  else
   call require(all(abs(b(:n,:)-expected)<=3e-13_dp*max(1._dp,abs(expected))),'DTRTRS numerical parity')
  end if
  groups=groups+1
 end do
 close(u);print *,'batch triangular Source passed',cases,groups
end program
