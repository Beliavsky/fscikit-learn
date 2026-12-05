program csc_quantile
 use sklearn,only:dp,quantile_transformer,quantile_transform,quantile_transform_rows,csc_matrix,csc_from_arrays,csr_matrix
 implicit none
 type(quantile_transformer)::model
 type(csc_matrix)::x,z
 type(csr_matrix)::rows
 x=csc_from_arrays(4,2,[1,3,5],[4,1,2,3],[8._dp,4._dp,2._dp,6._dp])
 model%n_quantiles=2;model%subsample=0;z=model%fit_transform(x)
 print *,'CSC QuantileTransformer mapped:',z%data
 rows=quantile_transform_rows(x,n_quantiles=2,subsample=0)
 print *,'CSR row quantile transformation:',rows%data
 z=quantile_transform(x,axis=1,n_quantiles=2,subsample=0)
 print *,'CSC row quantile adapter:',z%data
end program
