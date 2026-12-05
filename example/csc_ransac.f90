program csc_ransac
 use sklearn,only:dp,ransac_regressor,csc_matrix,csc_from_dense
 implicit none
 type(ransac_regressor)::model
 type(csc_matrix)::x
 real(dp)::a(20,2),y(20)
 integer::i
 do i=1,20
  a(i,:)=[real(i,dp),sin(real(i,dp))]
 end do
 y=2*a(:,1)-a(:,2)+.03_dp*cos(a(:,1));y(20)=y(20)+10;x=csc_from_dense(a)
 model%residual_threshold=.2_dp;model%random_state=17
 call model%fit(x,y)
 print *,'CSC RANSAC coefficients:',model%coef_
 print *,'CSC RANSAC inliers:',count(model%inlier_mask_)
end program
