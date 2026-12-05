program test_csc_free_scale
 use sklearn_common,only:dp,require
 use sklearn_csc,only:csc_matrix,csc_from_arrays
 use sklearn_standard_scaling,only:scale,scale_inplace
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
 use,intrinsic::ieee_exceptions
 implicit none
 type(csc_matrix)::x,z
 type(ieee_status_type)::status
 logical::first,second,f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i
 x=csc_from_arrays(4,1,[1,3],[1,2,3],[2._dp,4._dp,ieee_value(0._dp,ieee_positive_inf)])
 z=scale(x,with_mean=.false.,centering_corrected=first,scaling_corrected=second)
 call require(size(z%data)==2.and.all(abs(z%data-[2._dp,4._dp]/sqrt(2.75_dp))<1.e-14_dp), &
  'CSC scale copy prunes inactive infinity before validation')
 call require(.not.first.and..not.second.and.size(x%data)==3,'CSC scale preserves input capacity and correction flags')
 x=csc_from_arrays(4,1,[1,3],[1,2,3],[2._dp,4._dp,99._dp])
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call scale_inplace(x,with_mean=.false.)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC scale preserves complete IEEE state')
 call ieee_set_status(status)
 call require(all(x%data(:2)==z%data).and.x%data(3)==99,'CSC scale in-place touches active prefix only')
 x=csc_from_arrays(4,1,[1,3],[1,2,1,2,3,4],[2._dp,4._dp,3._dp,4._dp,5._dp,6._dp])
 call scale_inplace(x,with_mean=.false.)
 call require(all(x%data==[2._dp,4._dp,3._dp,4._dp,5._dp,6._dp]),'Source copy-pruned transpose makes in-place scale a no-op')
 x=csc_from_arrays(2,1,[1,2],[1],[1.e-10_dp]);z=scale(x,with_mean=.false.)
 call require(z%data(1)==x%data(1),'free scale thresholds variance rather than StandardScaler constant bound')
 x%n_rows=100000;x%n_cols=100000
 deallocate(x%indptr,x%indices,x%data)
 allocate(x%indptr(100001),x%indices(1),x%data(1))
 x%indptr=2;x%indptr(1)=1;x%indices=100000;x%data=2
 z=scale(x,with_mean=.false.);call scale_inplace(x,with_mean=.false.)
 call require(size(z%data)==1.and.all(z%data==x%data),'large CSC free scale stays sparse')
 print *,'CSC free scale copy/in-place, pruning, variance threshold, IEEE and sparse shape: PASS'
end program
