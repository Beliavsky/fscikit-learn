program projection_inverse_memory_probe
 use sklearn_common,only:dp,require
 use sklearn_random_projection,only:gaussian_random_projection
 use,intrinsic::iso_fortran_env,only:output_unit
 implicit none
 type(gaussian_random_projection)::model
 real(dp),allocatable::x(:,:),identity(:,:)
 integer::i,release,io
 allocate(x(2,100000));x=0
 model%n_components=3;model%compute_inverse_components=.true.;model%random_state=42
 call model%fit(x)
 identity=matmul(model%components_,model%inverse_components_)
 do i=1,3
  identity(i,i)=identity(i,i)-1
 end do
 call require(maxval(abs(identity))<1.e-11_dp,'wide projection inverse identity')
 print *,'economy inverse of 3 by 100000 components: PASS'
 ! The checker releases this owned process after observing its peak memory.
 flush(output_unit)
 read(*,*,iostat=io)release
end program
