program csc_imputer
 use sklearn,only:dp,simple_imputer,csc_matrix,csc_from_arrays
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(simple_imputer)::model
 type(csc_matrix)::x,z
 x=csc_from_arrays(3,2,[1,3,5],[1,3,1,2],[ieee_value(0._dp,ieee_quiet_nan),6._dp,2._dp,ieee_value(0._dp,ieee_quiet_nan)])
 model%add_indicator=.true.;z=model%fit_transform(x)
 print *,'CSC SimpleImputer statistics:',model%statistics_
 print *,'CSC imputed and indicator entries:',z%data
end program
