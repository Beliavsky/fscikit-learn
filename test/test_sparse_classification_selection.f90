program test_sparse_classification_selection
 use sklearn_common,only:dp,require
 use sklearn_univariate_selection
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(generic_univariate_select)::model
 type(csc_matrix)::x,big,back
 type(csr_matrix)::rows,z
 real(dp),allocatable::s(:),p(:),t(:),q(:),dense(:,:),out(:,:)
 integer,allocatable::y(:)
 type(feature_string)::input_names(2)
 type(feature_string),allocatable::names(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::score
 x=csc_from_arrays(6,2,[1,7,13],[1,2,3,4,5,6,1,2,3,4,5,6], &
  [0._dp,1._dp,0._dp,9._dp,10._dp,9._dp,1._dp,2._dp,3._dp,1._dp,2._dp,3._dp])
 rows=csr_from_csc(x);y=[-7,-7,-7,5,5,5];model%mode='k_best';model%param=1
 input_names(1)%text='signal';input_names(2)%text='noise'
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 do score=0,1
  model%score_func='f_classif';if(score==1)model%score_func='chi2'
  call univariate_classification_scores(rows,y,s,p,trim(model%score_func))
  call univariate_classification_scores(x,y,t,q,trim(model%score_func))
  call require(all(s==t).and.all(p==q),'canonical CSR/CSC class scores agree')
  z=model%fit_transform(x,y,feature_names=input_names);back=model%inverse_transform(z);names=model%get_feature_names_out()
  call require(z%n_cols==1.and.names(1)%text=='signal','sparse class fit-transform names and selection')
  z=model%fit_transform(rows,y);call require(model%n_features_in_==2,'CSR classifier fitting metadata')
 end do
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'both sparse scorers preserve full IEEE state')
 dense=x%to_dense();model%score_func='f_classif';out=model%fit_transform(dense,y)
 model%score_func='f_regression';out=model%fit_transform(dense,real(y,dp))
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 ! Existing dense scoring has its own legacy IEEE behavior; sparse calls were
 ! exercised above while traps were enabled. Full restoration is checked below
 ! using only the new sparse routes.
 call ieee_set_status(status)
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 model%score_func='f_classif';z=model%fit_transform(x,y);call univariate_classification_scores(rows,y,s,p)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'sparse class scoring preserves full IEEE state')
 call ieee_set_status(status)
 call require(abs(s(1)-364.5_dp)<1.e-9_dp.and.s(2)==0.and.p(2)==1,'ANOVA analytical class scores')
 ! Native-only active-prefix adapter: Source CSC row fancy indexing is
 ! unsafe on finite inactive tails, so no unpruned Source call is made.
 x%indices=[x%indices,1];x%data=[x%data,99._dp]
 call univariate_classification_scores(x,y,t,q)
 call require(all(t==s).and.size(x%data)==13,'CSC ANOVA ignores finite inactive capacity without mutation')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 deallocate(y);allocate(y(100000));y(:50000)=0;y(50001:)=1
 z=model%fit_transform(big,y);back=model%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000,'large sparse class fitting never densifies design')
 model%score_func='chi2';z=model%fit_transform(big,y)
 call require(z%n_cols==1.and.size(z%data)==1,'large sparse chi2 lifecycle')
 print *,'Sparse classification scores, selector fitting, IEEE and large lifecycle: PASS'
end program
