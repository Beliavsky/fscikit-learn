program sparse_model_partial
 use sklearn,only:dp,select_from_model,sgd_regressor,csr_matrix,csc_matrix,csc_from_arrays
 implicit none
 type(select_from_model)::selector
 type(sgd_regressor)::base
 type(csc_matrix)::x
 type(csr_matrix)::selected
 x=csc_from_arrays(4,2,[1,3,5],[1,3,2,4],[1._dp,2._dp,1._dp,1._dp])
 allocate(selector%estimator,source=base)
 call selector%partial_fit(x,[2._dp,0._dp,4._dp,0._dp])
 call selector%partial_fit(x,[2._dp,0._dp,4._dp,0._dp]);selected=selector%transform(x)
 print *,'Incremental sparse selected columns:',selected%n_cols
 print *,'Incremental sparse feature count:',selector%n_features_in_
end program
