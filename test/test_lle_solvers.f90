program test_lle_solvers
 use sklearn_common,only:dp,require
 use sklearn_locally_linear,only:locally_linear_embedding
 use sklearn_legacy_rng,only:legacy_random_state
 use sklearn_shift_invert,only:dense_shift_invert
 use sklearn_search_adapters,only:reset_search_clone,set_search_params
 use sklearn_parameter_space,only:parameter_set,param
 implicit none
 type(locally_linear_embedding)::model,other
 type(legacy_random_state)::stream,expected_stream
 type(parameter_set)::settings
 real(dp)::x(24,4),q(5,4),wide(8,8),tail(4),expected_tail(4),unused,diagonal(80,80),initial(80)
 real(dp),allocatable::z(:,:),again(:,:),values(:),vectors(:,:)
 integer::i,j,k,info,factor_info
 character(20)::arg
 character(8),parameter::methods(4)=[character(8)::'standard','hessian','modified','ltsa']
 call get_command_argument(1,arg)
 do i=1,24
  do j=1,4
   x(i,j)=sin(.731_dp*i*j)+cos(.213_dp*i*i+.191_dp*j)+.02_dp*i*j
  end do
 end do
 model%n_neighbors=11;model%n_components=2
 select case(arg)
 case('solver');model%eigen_solver='bad'
 case('tol');model%tol=-1
 case('max_iter');model%max_iter=0
 case('seed');model%random_state=-1
 case('fullwidth')
  wide=0
  do i=1,8
   wide(i,i)=1
  end do
  model%n_neighbors=4;model%n_components=7;model%eigen_solver='arpack';call model%fit(wide)
  error stop 'full-width guard missed'
 end select
 if(len_trim(arg)>0)then
  call model%fit(x);error stop 'solver control guard missed'
 end if
 q=x(:5,:)+.017_dp
 do k=1,4
  model%method=methods(k);model%eigen_solver='dense';call stream%seed(42);call expected_stream%seed(42)
  z=model%fit_transform(x,stream)
  call require(model%eigen_solver_used_=='dense','explicit dense LLE solver')
  call require(stream%uniform()==expected_stream%uniform(),'dense LLE leaves borrowed RNG unchanged')
  other=model;other%eigen_solver='arpack';other%random_state=42
  call stream%seed(42);call expected_stream%seed(42)
  again=other%fit_transform(x,stream)
  call require(other%eigen_solver_used_=='arpack','explicit ARPACK LLE solver')
  do i=1,24
   unused=expected_stream%uniform()
  end do
  do i=1,4
   tail(i)=stream%uniform();expected_tail(i)=expected_stream%uniform()
  end do
  call require(all(tail==expected_tail),'ARPACK LLE consumes one uniform per sample')
  call require(maxval(abs(matmul(z,transpose(z))-matmul(again,transpose(again))))<1.e-4_dp,'LLE solver subspace agreement')
  call reset_search_clone(other)
  call require(other%eigen_solver=='arpack'.and.other%random_state==42.and.other%max_iter==100,'LLE clone solver controls')
  call require(other%eigen_solver_used_==''.and..not.allocated(other%embedding_),'LLE clone clears solver diagnostics')
 end do
 allocate(settings%items(1));settings%items(1)%name='eigen_solver';settings%items(1)%value=param('dense')
 call set_search_params(other,settings)
 settings%items(1)%name='tol';settings%items(1)%value=param(2.e-5_dp);call set_search_params(other,settings)
 settings%items(1)%name='max_iter';settings%items(1)%value=param(7);call set_search_params(other,settings)
 settings%items(1)%name='random_state';settings%items(1)%value=param(9);call set_search_params(other,settings)
 call require(other%eigen_solver=='dense'.and.other%tol==2.e-5_dp.and.other%max_iter==7.and.other%random_state==9,'LLE solver parameter dispatch')
 diagonal=0
 do i=1,80
  diagonal(i,i)=1+.001_dp*i
  initial(i)=sin(real(i,dp))
 end do
 call dense_shift_invert(diagonal,3,initial,0._dp,0._dp,values,vectors,info,factor_info,max_iter=1)
 call require(factor_info==0.and.info==1,'shift-invert honors explicit iteration limit')
 print *,'LLE dense/ARPACK controls passed'
end program
