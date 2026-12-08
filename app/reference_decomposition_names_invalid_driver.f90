program reference_decomposition_names_invalid_driver
 use sklearn_common,only:dp
 use sklearn_decomposition,only:fast_ica,factor_analysis,kernel_pca
 implicit none
 type(fast_ica)::ica
 type(factor_analysis)::fa
 type(kernel_pca)::kpca
 real(dp)::x(9,3),z(9,2)
 character(:),allocatable::names(:)
 character(16)::arg
 integer::kind,mode,i
 call get_command_argument(1,arg);read(arg,*)kind
 call get_command_argument(2,arg);read(arg,*)mode
 do i=1,9
  x(i,:)=[sin(real(i,dp)),cos(.7_dp*i),sin(.37_dp*i)]
 end do
 ica%n_components=2;ica%max_iter=1;fa%n_components=2;fa%max_iter=1;kpca%n_components=2
 select case(kind)
 case(0)
  if(mode/=0)z=fa%fit_transform(x)
  if(mode==2)then
   names=fa%get_feature_names_out(['a','b'])
  else
   names=fa%get_feature_names_out(['a','b','c'])
  end if
 case(1)
  if(mode/=0)z=ica%fit_transform(x)
  if(mode==2)then
   names=ica%get_feature_names_out(['a','b'])
  else
   names=ica%get_feature_names_out(['a','b','c'])
  end if
 case(2)
  if(mode/=0)z=kpca%fit_transform(x)
  if(mode==2)then
   names=kpca%get_feature_names_out(['a','b'])
  else
   names=kpca%get_feature_names_out(['a','b','c'])
  end if
 end select
 do i=1,size(names)
  print '(a)',names(i)
 end do
end program
