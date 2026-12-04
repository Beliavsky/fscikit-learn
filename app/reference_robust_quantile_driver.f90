program reference_robust_quantile_driver
 use sklearn_common,only:dp
 use sklearn_robust_quantiles,only:robust_chi2_isf
 implicit none
 integer::u,v,n,i,p
 character(2048)::input,output
 call get_command_argument(1,input);call get_command_argument(2,output)
 open(newunit=u,file=trim(input),status='old')
 open(newunit=v,file=trim(output),status='replace')
 read(u,*)n
 do i=1,n
  read(u,*)p
  write(v,'(2(es26.17e3,1x))')robust_chi2_isf(p,.5_dp),robust_chi2_isf(p,.025_dp)
 end do
 close(u);close(v)
end program
