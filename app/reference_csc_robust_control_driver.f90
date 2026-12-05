program reference_csc_robust_control_driver
 use sklearn_common,only:dp,require
 use sklearn_csc,only:csc_matrix,csr_from_csc
 use sklearn_sparse,only:csr_matrix
 use sklearn_robust_scaling,only:robust_scaler
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(robust_scaler)::native,baseline
 type(csc_matrix)::x
 type(csr_matrix)::csr
 integer::u,cases,c,n,unit,scaling
 real(dp)::low,high
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 read(u,*)cases
 do c=1,cases
  read(u,*)scaling,unit,low,high
  read(u,*)x%n_rows,x%n_cols,n
  allocate(x%indptr(x%n_cols+1),x%indices(n),x%data(n))
  read(u,*)x%indptr;read(u,*)x%indices;read(u,*)x%data
  native=robust_scaler();native%with_centering=.false.;native%with_scaling=scaling/=0
  native%unit_variance=unit/=0;native%quantile_low=low;native%quantile_high=high
  baseline=native;csr=csr_from_csc(x)
  call native%fit(x);call baseline%fit(csr)
  call require(native%n_features_in_==baseline%n_features_in_,'CSC/CSR robust feature count parity')
  call require(allocated(native%scale_).eqv.allocated(baseline%scale_),'CSC/CSR robust scale allocation parity')
  if(allocated(native%scale_))call require(all(transfer(native%scale_,[0_int64])== &
   transfer(baseline%scale_,[0_int64])),'CSC robust scales match unchanged CSR implementation bitwise')
  deallocate(x%indptr,x%indices,x%data)
 end do
 print *,'CSC RobustScaler unchanged CSR controls: PASS',cases
end program
