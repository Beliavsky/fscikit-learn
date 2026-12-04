program reference_expected_information_csr_driver
 use sklearn_common,only:dp,require
 use sklearn_cluster_information,only:expected_mutual_information
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 character(2048)::input,output
 integer::u,v,nr,nc,nnz,n,i
 integer,allocatable::pointers(:),indices(:)
 real(dp),allocatable::data(:)
 type(csr_matrix)::table,before
 real(dp)::value,expected
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 call get_command_argument(1,input)
 if(trim(input)=='--memory')then
  n=1000000;table=csr_from_arrays(3,1000000000,[1,2,2,3],[1,1000000000],[500000._dp,500000._dp])
  value=expected_mutual_information(table,n)
  expected=expected_mutual_information(reshape([500000,0,0,500000],[2,2]),n)
  call require(abs(value-expected)<3.e-12_dp,'wide CSR EMI matches compact dense margins')
  allocate(pointers(n+1));pointers=2;pointers(1)=1;pointers(n+1)=3
  table=csr_from_arrays(n,1000000000,pointers,[1,1000000000],[2._dp,2._dp])
  value=expected_mutual_information(table,4)
  expected=expected_mutual_information(reshape([2,0,0,2],[2,2]),4)
  call require(abs(value-expected)<3.e-12_dp,'million-row/billion-column expected information')
  print *,'Million-row/billion-column CSR EMI; dense margins avoided: PASS'
  stop
 end if
 call get_command_argument(2,output);open(newunit=u,file=trim(input),status='old')
 read(u,*)nr,nc,nnz,n;allocate(pointers(nr+1),indices(nnz),data(nnz))
 read(u,*)pointers;read(u,*)indices;read(u,*)data;close(u)
 table=csr_from_arrays(nr,nc,pointers,indices,data);before=table
 call ieee_set_flag(ieee_all,.false.)
 if(mod(nr+nc+n,2)==1)call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 value=expected_mutual_information(table,n)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'CSR EMI IEEE state')
 call require(all(table%indptr==before%indptr).and.all(table%indices==before%indices),'CSR EMI structure unchanged')
 call require(all(transfer(table%data,[0_int64],nnz)==transfer(before%data,[0_int64],nnz)),'CSR EMI data bits unchanged')
 open(newunit=v,file=trim(output),status='replace');write(v,'(es26.17e3)')value;close(v)
end program
