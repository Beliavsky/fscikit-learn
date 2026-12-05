program csc_free_scale
 use sklearn,only:dp,csc_matrix,csc_from_arrays,scale,scale_inplace
 implicit none
 type(csc_matrix)::x,z
 x=csc_from_arrays(4,1,[1,3],[1,2,3],[2._dp,4._dp,99._dp])
 z=scale(x,with_mean=.false.)
 if(size(z%data)/=2.or.any(abs(z%data-[2._dp,4._dp]/sqrt(2.75_dp))>1.e-14_dp))error stop 'CSC free scale copy'
 print *,'CSC scale copy:',z%data
 call scale_inplace(x,with_mean=.false.)
 if(abs(x%data(1)-z%data(1))>1.e-14_dp.or.x%data(3)/=99)error stop 'CSC free scale in-place'
 print *,'CSC scale in-place:',x%data
end program
