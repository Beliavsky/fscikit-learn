program coordinate_cv_splits
 use sklearn,only:dp,elastic_net_cv,csc_matrix,csc_from_arrays,index_split
 implicit none
 type(elastic_net_cv)::model
 type(csc_matrix)::x
 real(dp)::y(6)
 x=csc_from_arrays(6,2,[1,4,7],[1,3,5,2,4,6],[1._dp,2._dp,3._dp,1._dp,1._dp,1._dp]);y=[2._dp,0._dp,4._dp,0._dp,6._dp,0._dp]
 allocate(model%splits(2))
 model%splits(1)%train=[1,2,3,4];model%splits(1)%test=[5,6]
 model%splits(2)%train=[1,3,5,6];model%splits(2)%test=[2,4]
 model%cv=3;model%alphas=[.1_dp,.01_dp];model%l1_ratios=[.5_dp,1._dp];call model%fit(x,y)
 print *,'Custom coordinate CV alpha:',model%alpha_
 print *,'Custom coordinate CV coefficients:',model%coef_
end program
