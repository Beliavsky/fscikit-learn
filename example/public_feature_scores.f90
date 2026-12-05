program public_feature_scores
 use sklearn,only:dp,f_classif,chi2,f_regression,csc_matrix,csc_from_arrays
 implicit none
 type(csc_matrix)::x
 real(dp),allocatable::scores(:)
 x=csc_from_arrays(6,2,[1,7,13],[1,2,3,4,5,6,1,2,3,4,5,6], &
  [0._dp,1._dp,0._dp,9._dp,10._dp,9._dp,1._dp,2._dp,3._dp,1._dp,2._dp,3._dp])
 scores=f_classif(x,[0,0,0,1,1,1]);print *,'Public sparse ANOVA scores:',scores
 scores=chi2(x,[0,0,0,1,1,1]);print *,'Public sparse chi2 scores:',scores
 scores=f_regression(x,[0._dp,0._dp,0._dp,1._dp,1._dp,1._dp]);print *,'Public sparse regression scores:',scores
end program
