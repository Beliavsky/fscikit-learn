program csc_binary
 use sklearn,only:dp,binarizer,binarize,binarize_inplace,add_dummy_feature,csc_matrix,csc_from_arrays
 implicit none
 type(binarizer)::model
 type(csc_matrix)::x,z
 x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3],[1._dp,-2._dp,3._dp,-5._dp])
 z=model%fit_transform(x)
 print *,'CSC Binarizer entries:',z%data
 call binarize_inplace(x,2._dp)
 z=add_dummy_feature(x,0._dp)
 print *,'CSC dummy feature entries:',z%data
end program
