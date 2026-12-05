program test_kbest_sparse
 use sklearn_common,only:dp,require
 use sklearn_feature_selection,only:select_k_best
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_arrays,csr_from_csc
 use sklearn_feature_extraction,only:feature_string
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 type(select_k_best)::model
 type(csc_matrix)::x,big,back
 type(csr_matrix)::rows,z
 type(feature_string)::input_names(6)
 type(feature_string),allocatable::names(:)
 real(dp),allocatable::scores(:),y(:),dense(:,:),selected(:,:)
 logical,allocatable::mask(:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::j
 model=select_k_best(2)
 do j=1,6;input_names(j)%text=achar(96+j);end do
 call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_halting_mode(ieee_invalid,.true.);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 call model%fit_scores([1._dp,4._dp,4._dp,ieee_value(0._dp,ieee_quiet_nan), &
  -ieee_value(0._dp,ieee_positive_inf),ieee_value(0._dp,ieee_positive_inf)],feature_names=input_names)
 mask=model%get_support();names=model%get_feature_names_out()
 call require(all(model%get_support_indices()==[3,6]).and.names(1)%text=='c'.and.names(2)%text=='f','stable top-k ties and NaNs')
 model%k=0;mask=model%get_support()
 call require(.not.any(mask).and.count(model%support_)==2,'query follows changed k while support cache retains fit mask')
 model%k=10;mask=model%get_support();call require(all(mask),'oversized k returns all features')
 model%k_all=.true.;model%k=-1;mask=model%get_support();call require(all(mask),'k_all bypasses integer control')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'custom SelectKBest preserves IEEE state')
 call ieee_set_status(status)
 model=select_k_best(1)
 x=csc_from_arrays(6,2,[1,7,13],[1,2,3,4,5,6,1,2,3,4,5,6], &
  [0._dp,1._dp,0._dp,9._dp,10._dp,9._dp,1._dp,2._dp,3._dp,1._dp,2._dp,3._dp])
 rows=csr_from_csc(x);y=[0._dp,0._dp,0._dp,1._dp,1._dp,1._dp]
 z=model%fit_transform(x,[0,0,0,1,1,1]);back=model%inverse_transform(z)
 call require(z%n_cols==1.and.allocated(model%pvalues_).and.model%n_features_in_==2,'CSC classification fit metadata')
 model%score_func='chi2';z=model%fit_transform(rows,[0,0,0,1,1,1]);model%score_func='auto'
 z=model%fit_transform(rows,y);z=model%fit_transform(x,y)
 dense=x%to_dense();selected=model%fit_transform(dense,[0,0,0,1,1,1]);selected=model%fit_transform(dense,y)
 call model%fit_scores([1._dp,2._dp]);call require(.not.allocated(model%pvalues_).and. &
  .not.allocated(model%feature_names_in_),'refit clears old probabilities/names')
 ! Inherited native active-prefix adapter; the equivalent unpruned Source
 ! CSC ANOVA row selection is unsafe, as pinned in the capacity guard record.
 x%indices=[x%indices,1];x%data=[x%data,99._dp]
 z=model%fit_transform(x,[0,0,0,1,1,1])
 call require(size(x%data)==13.and.z%n_cols==1,'SelectKBest retains finite inactive CSC storage')
 ! Sorting a random-sized feature vector must use stable O(p log p) merging.
 allocate(scores(100000));scores=[(sin(real(j,dp)),j=1,100000)];model%k=1;call model%fit_scores(scores)
 call require(all(model%get_support_indices()==[maxloc(scores,dim=1)]),'large stable score ordering')
 big%n_rows=100000;big%n_cols=100000
 allocate(big%indptr(100001),big%indices(1),big%data(1));big%indptr=1;big%indptr(100001)=2;big%indices=100000;big%data=8
 scores=0;scores(100000)=1;call model%fit_scores(scores);z=model%transform(big);back=model%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000,'large sparse SelectKBest lifecycle')
 deallocate(y);allocate(y(100000));y(:50000)=0;y(50001:)=1
 z=model%fit_transform(big,y);back=model%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000,'large sparse regression fit dispatch')
 z=model%fit_transform(big,int(y));back=model%inverse_transform(z)
 call require(z%n_cols==1.and.size(z%data)==1.and.back%n_cols==100000,'large sparse classification fit dispatch')
 print *,'SelectKBest sparse fitting, stable scores, names, controls, IEEE and large lifecycle: PASS'
end program
