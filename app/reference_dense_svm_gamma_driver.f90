program reference_dense_svm_gamma_driver
 use sklearn_common,only:dp
 use sklearn_libsvm_sparse,only:libsvm_dense_scale_gamma
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp),allocatable::x(:,:)
 integer::u,v,n,p,cases,i
 real(dp)::gamma
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 character(512)::input_file,output_file
 call get_command_argument(1,input_file);call get_command_argument(2,output_file)
 open(newunit=u,file=trim(input_file),status='old');open(newunit=v,file=trim(output_file),status='replace')
 read(u,*)cases
 do i=1,cases
  read(u,*)n,p;allocate(x(n,p));read(u,*)x
  call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
  gamma=libsvm_dense_scale_gamma(x)
  call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
  write(v,'(i0,1x,z16.16,1x,i0)')i,transfer(gamma,0_int64),merge(1,0,all(f0.eqv.f1).and.all(h0.eqv.h1))
  deallocate(x)
 end do
 close(u);close(v)
end program
