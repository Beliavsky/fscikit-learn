program csc_polynomial
 use sklearn,only:dp,polynomial_features,csc_matrix,csc_from_arrays
 implicit none
 type(polynomial_features)::model
 type(csc_matrix)::x,z
 x=csc_from_arrays(2,2,[1,4,5],[1,1,2,1],[2._dp,3._dp,4._dp,5._dp])
 model%include_bias=.false.;z=model%fit_transform(x)
 print *,'CSC quadratic stored entries:',size(z%data)
 model%degree=4;z=model%fit_transform(x)
 print *,'CSC degree-four columns:',z%n_cols
end program
