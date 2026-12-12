program test_projection_pinv
 use sklearn_common,only:dp,require
 use sklearn_projection_pinv,only:projection_pseudoinverse
 use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
 use sklearn_sparse,only:csr_from_dense,csr_matrix
 use,intrinsic::ieee_arithmetic
 use,intrinsic::ieee_exceptions
 implicit none
 real(dp)::a(2,2),x(4,3),z(4,2),expected(2,2)
 real(dp),allocatable::inverse(:,:),back(:,:),again(:,:),wide(:,:),identity(:,:)
 type(gaussian_random_projection)::model
 type(sparse_random_projection)::sparse
 type(csr_matrix)::latent
 type(ieee_status_type)::saved
 logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
 integer::i
 character(24)::arg
 call get_command_argument(1,arg)
 a=0;a(1,1)=1;a(2,2)=5.e-16_dp
 if(arg=='cache_unfitted')then
  model%components_=a;model%compute_inverse_components=.true.;back=model%inverse_transform(a);error stop 'missing cache accepted'
 end if
 if(arg=='nonfinite')then
  a(1,1)=ieee_value(0._dp,ieee_quiet_nan);inverse=projection_pseudoinverse(a);error stop 'nonfinite components accepted'
 end if
 inverse=projection_pseudoinverse(a);expected=0;expected(1,1)=1;expected(2,2)=2.e15_dp
 call require(maxval(abs((inverse-expected)/max(abs(expected),1._dp)))<1.e-15_dp,'SciPy default cutoff retains small second singular value')
 a(2,2)=2*epsilon(1._dp);inverse=projection_pseudoinverse(a)
 call require(inverse(2,2)==0,'strict source cutoff excludes equality')
 allocate(wide(3,20000));wide=0
 do i=1,20000
  wide(:,i)=[1._dp,sin(real(i,dp)),cos(real(i,dp))]
 end do
 inverse=projection_pseudoinverse(wide);identity=matmul(wide,inverse)
 call require(all(shape(inverse)==[20000,3]),'economy inverse dimensions')
 do i=1,3
  identity(i,i)=identity(i,i)-1
 end do
 call require(maxval(abs(identity))<1.e-12_dp,'wide full-row-rank right inverse')
 call ieee_get_status(saved);call ieee_set_halting_mode(ieee_all,.false.)
 call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_invalid,.true.)
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 a=0;a(1,1)=1.e-310_dp;a(2,2)=1.e-310_dp;inverse=projection_pseudoinverse(a)
 model%components_=a;back=model%inverse_transform(a)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'pseudoinverse preserves caller IEEE state')
 call ieee_set_status(saved)
 x=reshape([(sin(real(i,dp)),i=1,12)],[4,3]);model%n_components=2;model%compute_inverse_components=.true.
 call model%fit(x);z=model%transform(x);back=model%inverse_transform(z);latent=csr_from_dense(z)
 again=model%inverse_transform(latent);call require(maxval(abs(back-again))<1.e-14_dp,'dense/CSR cached inverse maps')
 model%compute_inverse_components=.false.;model%components_=2*model%components_;again=model%inverse_transform(z)
 call require(maxval(abs(back/2-again))<1.e-14_dp,'disabling cache recomputes current components')
 print *,'projection economy pseudoinverse and IEEE contracts passed'
end program
