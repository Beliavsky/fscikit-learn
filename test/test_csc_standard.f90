program test_csc_standard
 use sklearn_common,only:dp,require
 use sklearn_standard_scaling,only:standard_scaler
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csc_from_csr
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan,ieee_positive_inf,ieee_is_nan
 use,intrinsic::ieee_exceptions
 implicit none
 type(standard_scaler)::model,whole
 type(csc_matrix)::x,big
 type(csr_matrix)::z,back
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i
 x=csc_from_arrays(4,3,[1,2,3,5],[1,1,1,2],[8._dp,1._dp,2._dp,5._dp])
 model%with_mean=.false.;whole%with_mean=.false.
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 z=model%fit_transform(x,sample_weight=1._dp)
 call model%partial_fit(x)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'CSC StandardScaler preserves caller IEEE state')
 call ieee_set_status(status)
 call require(all(model%mean_==[2._dp,.25_dp,1.75_dp]).and.all(model%var_==[12._dp,.1875_dp,4.1875_dp]),'CSC fitted moments')
 call require(all(model%n_samples_seen_==8).and.model%sample_count_scalar_.and.model%sample_count_real_,'CSC count metadata')
 back=model%inverse_transform(csc_from_csr(z))
 call require(all(abs(back%data-x%data)<1.e-13_dp),'CSC query round trip returns CSR')
 call whole%fit(x,[1._dp,1._dp,1._dp,1._dp])
 call require(all(whole%scale_==model%scale_),'CSC vector and scalar weight adapters')
 x=csc_from_arrays(2,2,[1,3,5],[2,1,1,2],[1._dp,3._dp,ieee_value(0._dp,ieee_quiet_nan),4._dp])
 model%with_std=.false.;call model%fit(x)
 call require(.not.allocated(model%mean_).and..not.allocated(model%scale_).and.all(model%n_samples_seen_==[2._dp,1._dp]), &
  'CSC disabled moments retain missing-value counts')
 x=csc_from_arrays(2,2,[1,2,3],[1,2,1],[3._dp,4._dp,ieee_value(0._dp,ieee_positive_inf)])
 z=model%transform(x)
 call require(z%nnz()==2.and.all(z%data==[3._dp,4._dp]),'CSC transform discards inactive infinity before value validation')
 back=model%inverse_transform(x)
 call require(all(back%data==z%data),'CSC inverse also converts before value validation')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1))
 big%indptr=2;big%indptr(1)=1;big%indices=100000;big%data=2
 model%with_std=.true.;call model%fit(big)
 call require(size(model%scale_)==100000.and.model%mean_(1)==2.e-5_dp,'large CSC estimator remains sparse')
 z=model%transform(big);back=model%inverse_transform(csc_from_csr(z))
 call require(size(z%data)==1.and.abs(back%data(1)-2)<1.e-14_dp,'large CSC transform remains sparse')
 print *,'CSC StandardScaler fit/partial/transform/inverse, weights, IEEE and large sparse lifecycle: PASS'
end program
