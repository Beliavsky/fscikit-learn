program test_expected_information
 use sklearn_common,only:dp,require
 use sklearn_expected_information,only:expected_information_counts
 use sklearn_cluster_information_integer,only:expected_mutual_information,adjusted_mutual_info_score
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 real(dp)::value
 integer::i,n,j
 integer,parameter::sizes(4)=[3,7,16,31]
 integer,allocatable::y(:),p(:)
 value=expected_mutual_information(reshape([2,0,0,2],[2,2]),4)
 call require(abs(value-log(2._dp)/3)<1.e-14_dp,'balanced hypergeometric EMI')
 value=expected_information_counts([0_int64,2_int64,2_int64],[2_int64,0_int64,2_int64],4)
 call require(abs(value-log(2._dp)/3)<1.e-14_dp,'EMI zero margins')
 call require(expected_information_counts([0_int64,0_int64],[0_int64,0_int64],0)==0,'zero-mass EMI')
 do i=1,size(sizes)
  n=sizes(i);y=[(j,j=1,n)];p=-y
  value=adjusted_mutual_info_score(y,p)
  call require(abs(value-1._dp)<3.e-12_dp,'Source singleton AMI formerly needed a rounding certificate')
 end do
 print *,'Expected information mixed-gamma formulas and zero-margin conventions: PASS'
end program
