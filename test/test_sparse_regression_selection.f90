program test_sparse_regression_selection
 use sklearn_common,only:dp,require
 use sklearn_univariate_selection
 use sklearn_mutual_info,only:r_regression
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(generic_univariate_select)::model
 type(csc_matrix)::x,big,back,zeros
 type(csr_matrix)::rows,z
 type(feature_string)::input_names(2)
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::y(:),r(:),s(:),p(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 x=csc_from_arrays(7,2,[1,8,12],[1,2,3,4,5,6,7,1,3,5,7], &
  [-3._dp,-2._dp,-1._dp,0._dp,1._dp,2._dp,3._dp,1._dp,1._dp,1._dp,1._dp])
 y=[-3._dp,-1._dp,-1._dp,0._dp,1._dp,1._dp,3._dp];rows=csr_from_csc(x)
 input_names(1)%text='signal';input_names(2)%text='noise';model%mode='k_best';model%param=1
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 r=r_regression(x,y);call univariate_regression_scores(x,y,s,p)
 z=model%fit_transform(x,y,feature_names=input_names);back=model%inverse_transform(z);names=model%get_feature_names_out()
 call require(r(1)>.9_dp.and.abs(r(2))<1.e-15_dp.and.s(1)>10.and.s(2)==0,'sparse regression signal scores')
 call require(z%n_cols==1.and.names(1)%text=='signal','sparse regression fitting names and projection')
 z=model%fit_transform(rows,y);call univariate_regression_scores(rows,y,s,p,center=.false.,force_finite=.false.)
 zeros=csc_from_arrays(3,1,[1,1],[integer::],[real(dp)::]);r=r_regression(zeros,[1._dp,2._dp,3._dp],force_finite=.false.)
 call require(ieee_is_nan(r(1)),'force_finite false preserves undefined correlation')
 r=r_regression(zeros,[1._dp,2._dp,3._dp]);call require(r(1)==0,'force_finite true replaces NaN correlation')
 call univariate_regression_scores(zeros,[1._dp,2._dp,3._dp],s,p)
 call require(s(1)==0.and.p(1)==1,'constant feature force_finite regression scores')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'sparse regression lifecycle preserves IEEE status')
 call ieee_set_status(status)
 ! Finite inactive capacity is ignored by statistics and retained unchanged.
 x%indices=[x%indices,1];x%data=[x%data,99._dp];r=r_regression(x,y)
 call require(r(1)>.9_dp.and.size(x%data)==12,'sparse correlations preserve inactive buffers')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 deallocate(y);allocate(y(100000));y(:50000)=0;y(50001:)=1
 z=model%fit_transform(big,y);back=model%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000,'large sparse regression lifecycle never densifies design')
 print *,'Sparse regression correlations, selector fitting, IEEE and large lifecycle: PASS'
end program
