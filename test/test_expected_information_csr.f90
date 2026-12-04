program test_expected_information_csr
 use sklearn_common,only:dp,require
 use sklearn_cluster_information,only:expected_mutual_information,contingency_matrix_csr
 use sklearn_sparse,only:csr_matrix,csr_from_arrays
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(csr_matrix)::table,before
 real(dp)::value,expected
 integer(int64)::labels(4)
 logical::flags(size(ieee_all)),modes(size(ieee_all)),after(size(ieee_all)),after_modes(size(ieee_all))
 table=csr_from_arrays(2,2,[1,4,5],[2,1,1,2],[0._dp,1._dp,1._dp,2._dp]);before=table
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_inexact,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 value=expected_mutual_information(table,4)
 expected=expected_mutual_information(reshape([2,0,0,2],[2,2]),4)
 call require(abs(value-expected)<1.e-15_dp,'CSR EMI duplicates/zeros match dense counts')
 call require(all(table%data==before%data).and.all(table%indices==before%indices).and. &
  all(table%indptr==before%indptr),'CSR EMI preserves raw storage')
 table=csr_from_arrays(3,1000000000,[1,2,2,3],[1,1000000000],[2._dp,2._dp])
 call require(abs(expected_mutual_information(table,4)-expected)<1.e-15_dp,'CSR EMI wide zero margins')
 table=csr_from_arrays(2,3,[1,2,3],[3,3],[2._dp,2._dp])
 call require(expected_mutual_information(table,4)==expected_mutual_information(reshape([0,0,0,0,2,2],[2,3]),4), &
  'occupied single column retains original extent semantics')
 labels=[huge(1_int64),huge(1_int64),-huge(1_int64),-huge(1_int64)]
 table=contingency_matrix_csr(labels,['a','a','b','b'])
 call require(abs(expected_mutual_information(table,4)-expected)<1.e-15_dp,'typed CSR contingency composition')
 table=csr_from_arrays(2,2,[1,1,1],[integer::],[real(dp)::])
 call require(expected_mutual_information(table,0)==0,'empty stored CSR zero-mass EMI')
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'CSR EMI preserves IEEE state')
 print *,'CSR expected mutual information, raw storage, zero margins, typed composition and IEEE state: PASS'
end program
