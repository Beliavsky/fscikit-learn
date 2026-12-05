program glm_loss_scores
 use sklearn,only:dp,tweedie_regressor,csc_from_dense
 implicit none
 type(tweedie_regressor)::model
 real(dp)::x(5,1),y(5)
 x(:,1)=[-2._dp,-1._dp,0._dp,1._dp,2._dp];y=1+x(:,1)
 model%power=-2;model%link='identity';model%alpha=.1_dp;call model%fit(x,y)
 print *,'GLM loss D2 dense:',model%score(x,y)
 print *,'GLM loss D2 CSC scalar weights:',model%score(csc_from_dense(x),y,2._dp)
end program
