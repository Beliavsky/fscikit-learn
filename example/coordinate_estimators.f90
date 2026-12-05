program coordinate_estimators
 use sklearn,only:dp,elastic_net,lasso,csc_matrix,csc_from_arrays
 implicit none
 type(elastic_net)::model
 type(lasso)::positive
 type(csc_matrix)::x
 real(dp)::y(4)
 x=csc_from_arrays(4,2,[1,3,5],[1,3,2,4],[1._dp,2._dp,1._dp,1._dp]);y=[2._dp,0._dp,4._dp,0._dp]
 model%alpha=.01_dp;call model%fit(x,y)
 positive%alpha=.01_dp;positive%positive=.true.;call positive%fit(x,y)
 print *,'Sparse coordinate coefficients:',model%coef_
 print *,'Sparse coordinate dual gap:',model%dual_gap_
end program
