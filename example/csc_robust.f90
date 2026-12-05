program csc_robust
 use sklearn,only:dp,robust_scaler,robust_scale,csc_matrix,csc_from_arrays
 implicit none
 type(robust_scaler)::model
 type(csc_matrix)::x,z
 x=csc_from_arrays(4,2,[1,3,5],[4,1,2,3],[8._dp,4._dp,-2._dp,6._dp])
 model%with_centering=.false.;z=model%fit_transform(x)
 print *,'CSC RobustScaler quantile scales:',model%scale_
 z=robust_scale(x,with_centering=.false.,axis=1)
 print *,'CSC row robust scaling:',z%data
end program
