program randomized_svd_example
  use sklearn,only:dp,randomized_svd,randomized_svd_result
  implicit none
  real(dp)::a(3,4)
  type(randomized_svd_result)::factors
  a(1,:)=[1._dp,2._dp,3._dp,5._dp]
  a(2,:)=[3._dp,4._dp,5._dp,6._dp]
  a(3,:)=[7._dp,8._dp,9._dp,10._dp]
  factors=randomized_svd(a,n_components=2,random_state=42)
  print *,'Singular values:',factors%s
  print *,'Rank-two reconstruction error:', &
    sqrt(sum((a-matmul(factors%u*spread(factors%s,1,3),factors%vt))**2))
end program
