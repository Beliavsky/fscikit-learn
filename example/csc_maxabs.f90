program csc_maxabs
 use sklearn,only:dp,maxabs_scaler,csc_matrix,csc_from_arrays,maxabs_scale
 implicit none
 type(maxabs_scaler)::model
 type(csc_matrix)::x,z
 x=csc_from_arrays(3,2,[1,4,5],[2,1,2,3],[1._dp,-2._dp,3._dp,-5._dp])
 z=model%fit_transform(x)
 if(any(model%max_abs_/=[4._dp,5._dp]).or.x%nnz()/=3)error stop 'CSC maxabs fit'
 print *,'CSC MaxAbsScaler maxima:',model%max_abs_
 call model%partial_fit(x)
 if(model%n_samples_seen_/=6)error stop 'CSC maxabs stream'
 z=maxabs_scale(x,axis=1)
 print *,'CSC row maxabs:',z%data
end program
