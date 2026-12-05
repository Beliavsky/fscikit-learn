program csc_dot
  use sklearn,only:dp,csc_matrix,csc_from_arrays,safe_sparse_dot
  implicit none
  type(csc_matrix)::a,b,c
  real(dp),allocatable::dense(:,:)
  a=csc_from_arrays(2,3,[1,3,4,5],[1,2,1,2],[1._dp,2._dp,3._dp,4._dp])
  b=csc_from_arrays(3,2,[1,3,4],[1,3,2],[5._dp,6._dp,7._dp])
  call safe_sparse_dot(a,b,c)
  if(any(c%data/=[34._dp,5._dp,21._dp]))error stop 'CSC sparse dot'
  print *,'CSC sparse dot:',c%data
  call safe_sparse_dot(a,b,dense)
  if(any(dense/=reshape([5._dp,34._dp,21._dp,0._dp],[2,2])))error stop 'CSC dense dot'
  print *,'CSC dense dot:',dense
end program
