program csc_scaling_example
  use sklearn,only:dp,csc_matrix,csc_from_dense,csc_from_arrays,inplace_row_scale,inplace_column_scale
  implicit none
  type(csc_matrix)::x
  real(dp)::a(3,2)
  integer::i
  a(1,:)=[1,0];a(2,:)=[2,3];a(3,:)=[0,4]
  x=csc_from_dense(a)
  call inplace_column_scale(x,[2._dp,-1._dp]);call inplace_row_scale(x,[1,-2,0])
  if(any(x%data/=[2._dp,-8._dp,6._dp,0._dp]))error stop 'incorrect CSC facade scaling'
  print *,'CSC typed scale:',x%data
  x=csc_from_arrays(3,1,[1,4],[1,2,3,1,2,3,1,2],[(real(i,dp),i=1,8)])
  call inplace_row_scale(x,[2._dp,3._dp,4._dp])
  if(any(x%data/=[(real(i,dp),i=1,8)]))error stop 'incorrect Source transpose-pruning behavior'
  print *,'CSC copied-transpose scale:',x%data(:3)
end program
