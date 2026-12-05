program csc_glm
 use sklearn,only:dp,poisson_regressor,gamma_regressor,csc_matrix,csc_from_dense
 implicit none
 type(poisson_regressor)::counts
 type(gamma_regressor)::positive
 type(csc_matrix)::x
 real(dp)::a(20,2),y(20)
 integer::i
 do i=1,20
  a(i,:)=[sin(real(i,dp)),cos(real(i,dp))]
 end do
 y=exp(.2_dp+.3_dp*a(:,1)-.1_dp*a(:,2));x=csc_from_dense(a)
 call counts%fit(x,y);positive%solver='newton-cholesky';call positive%fit(x,y)
 print *,'CSC GLM Poisson coefficients:',counts%coef_
 print *,'CSC GLM Gamma coefficients:',positive%coef_
end program
