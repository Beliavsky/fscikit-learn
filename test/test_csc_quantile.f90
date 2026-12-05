program test_csc_quantile
 use sklearn_common,only:dp,require
 use sklearn_quantile_transform,only:quantile_transformer,quantile_transform,quantile_transform_rows
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(quantile_transformer)::model
 type(csc_matrix)::x,z,back,big
 type(csr_matrix)::rows,converted
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(4,2,[1,3,5],[4,1,2,3,1],[8._dp,4._dp,2._dp,6._dp,99._dp])
 model%n_quantiles=2;model%subsample=0
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x);back=model%inverse_transform(z)
 rows=quantile_transform_rows(x,n_quantiles=2,subsample=0)
 z=quantile_transform(x,axis=1,n_quantiles=2,subsample=0)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC quantile preserves caller IEEE state')
 call ieee_set_status(status)
 call require(all(model%quantiles_(:,1)==[0._dp,8._dp]).and.all(model%quantiles_(:,2)==[0._dp,6._dp]), &
  'CSC quantiles use implicit zeros and ignore capacity')
 call require(size(x%data)==5.and.size(back%data)==4,'CSC fitting preserves input; queries copy-prune')
 converted=csr_from_csc(z)
 call require(all(converted%data==rows%data).and.all(converted%indices==rows%indices), &
  'CSC row adapter matches exact CSR row result')
 x=csc_from_arrays(2,2,[1,2,3],[2,1,2],[4._dp,2._dp,ieee_value(0._dp,ieee_positive_inf)])
 z=model%transform(x);call require(size(z%data)==2,'CSC queries prune inactive infinity')
 rows=quantile_transform_rows(x,n_quantiles=2,subsample=0)
 call require(size(rows%data)==2,'row conversion prunes inactive infinity before fitting')
 x=csc_from_arrays(4,1,[1,3],[1,1],[2._dp,6._dp]);z=model%fit_transform(x)
 call require(size(z%data)==2.and.all(z%indices==[1,1]),'CSC quantile retains raw duplicate storage')
 x=csc_from_arrays(2,1,[1,3],[1,2],[ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_quiet_nan)])
 call model%fit(x);call require(all(ieee_is_nan(model%quantiles_)),'CSC all-missing quantiles remain NaN')
 model%ignore_implicit_zeros=.true.;x=csc_from_arrays(3,1,[1,1],[integer::],[real(dp)::]);call model%fit(x)
 call require(all(model%quantiles_==0),'empty ignored-zero columns have zero quantiles')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=8
 model%ignore_implicit_zeros=.false.;z=model%fit_transform(big)
 call require(size(z%data)==1.and.z%data(1)==1,'large CSC quantile lifecycle stays sparse')
 print *,'CSC QuantileTransformer sampling, formats, IEEE and large sparse lifecycle: PASS'
end program
