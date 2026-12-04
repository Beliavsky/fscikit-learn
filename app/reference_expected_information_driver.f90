program reference_expected_information_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster_information_integer,only:adjusted_mutual_info_score,normalized_mutual_info_score, &
  expected_mutual_information,contingency_matrix
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 character(2048)::input,output
 character(10),parameter::methods(4)=[character(10)::'min','geometric','arithmetic','max']
 integer::u,v,mode,n,r,s,i
 integer,allocatable::y(:),p(:)
 integer(int64),allocatable::counts(:,:)
 real(dp)::values(9)
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;counts=reshape([500000_int64,0_int64,0_int64,500000_int64],[2,2])
  values(1)=expected_mutual_information(counts,n)
  call require(values(1)>0.and.values(1)<1.e-4_dp,'million-sample balanced expected information')
  print *,'Million-sample expected information; bounded factorial caches: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)mode,n,r,s
 if(mode==0)then
  allocate(y(n),p(n));if(n>0)then
   read(u,*)y;read(u,*)p
  end if
  do i=1,4
   values(i)=adjusted_mutual_info_score(y,p,average_method=methods(i))
   values(i+4)=normalized_mutual_info_score(y,p,average_method=methods(i))
  end do
  values(9)=0
  if(n>0)then
   counts=contingency_matrix(y,p);values(9)=expected_mutual_information(counts,n)
  end if
 else
  allocate(counts(r,s))
  do i=1,r
   read(u,*)counts(i,:)
  end do
  values=expected_mutual_information(counts,n)
 end if
 close(u);open(newunit=v,file=trim(output),status='replace');write(v,'(9es26.17e3)')values;close(v)
end program
