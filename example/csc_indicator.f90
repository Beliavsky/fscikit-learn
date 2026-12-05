program csc_indicator
 use sklearn,only:dp,missing_indicator,csc_matrix,csc_from_arrays
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(missing_indicator)::model
 type(csc_matrix)::x,z
 logical,allocatable::dense(:,:)
 x=csc_from_arrays(3,2,[1,4,4],[2,2,1],[ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_quiet_nan),7._dp])
 z=model%fit_transform(x)
 print *,'CSC MissingIndicator stored entries:',z%data
 dense=model%transform_dense(x)
 print *,'Logical missing positions:',count(dense)
end program
