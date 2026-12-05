program csc_huber
 use sklearn,only:dp,huber_regressor,csc_matrix,csc_from_dense
 implicit none
 type(huber_regressor)::model
 type(csc_matrix)::x
 real(dp)::a(8,2),y(8)
 integer::i
 do i=1,8
  a(i,:)=[real(i,dp),sin(real(i,dp))]
 end do
 y=2*a(:,1)-a(:,2);y(8)=y(8)+10;x=csc_from_dense(a)
 call model%fit(x,y)
 print *,'CSC Huber coefficients:',model%coef_
 print *,'CSC Huber score:',model%score(x,y)
end program
