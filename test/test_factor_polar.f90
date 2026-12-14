program test_factor_polar
  use sklearn_common,only:dp,require
  use sklearn_factor_rotation,only:factor_ortho_rotation
  use sklearn_economy_svd,only:economy_svd_right
  use sklearn_factor_analysis,only:factor_analysis
  use,intrinsic::ieee_exceptions
  implicit none
  type(factor_analysis)::model
  real(dp)::a(9,3),zero(4,3),scalar(1,1)
  real(dp),allocatable::c(:,:),r(:,:),s(:),u(:,:),vt(:,:),identity(:,:),cov(:,:)
  logical::converged,flags(size(ieee_all)),modes(size(ieee_all)),now_flags(size(ieee_all)),now_modes(size(ieee_all))
  integer::i,j,it
  character(24)::arg
  call get_command_argument(1,arg)
  do j=1,3
    do i=1,9
      a(i,j)=sin(real(i*j,dp)*.31_dp)+.1_dp*j
    end do
  end do
  if(arg=='method')then
    call factor_ortho_rotation(a,'bad',c,r,it,converged)
    error stop 'invalid rotation unexpectedly accepted'
  end if
  if(arg=='iterations')then
    call factor_ortho_rotation(a,'varimax',c,r,it,converged,max_iter=-1)
    error stop 'negative iterations unexpectedly accepted'
  end if
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  call economy_svd_right(a,s,vt,u)
  call require(maxval(abs(matmul(u*spread(s,1,9),vt)-a))<1.e-12_dp,'economy left factors reconstruct input')
  identity=0*matmul(transpose(a),a)
  do i=1,3
    identity(i,i)=1
  end do
  do j=1,2
    if(j==2)a(:,3)=a(:,1)
    call factor_ortho_rotation(a,'varimax',c,r,it,converged)
    call require(maxval(abs(matmul(transpose(r),r)-identity))<1.e-12_dp,'polar rotation remains orthogonal at rank loss')
    call require(maxval(abs(matmul(transpose(c),c)-matmul(a,transpose(a))))<1.e-11_dp,'polar rotation preserves loading covariance')
    call factor_ortho_rotation(a,'quartimax',c,r,it,converged,max_iter=0)
    call require(it==0.and..not.converged.and.all(c==transpose(a)),'zero iterations preserve Source identity rotation')
  end do
  zero=0;call factor_ortho_rotation(zero,'quartimax',c,r,it,converged)
  call require(it==100.and..not.converged.and.all(c==0),'zero objective runs the Source iteration cap')
  scalar=2;call factor_ortho_rotation(scalar,'quartimax',c,r,it,converged)
  call require(it==2.and.converged.and.abs(c(1,1))==2,'scalar posterior SVD and stopping')
  call ieee_get_flag(ieee_all,now_flags);call ieee_get_halting_mode(ieee_all,now_modes)
  call require(all(flags.eqv.now_flags).and.all(modes.eqv.now_modes),'factor polar helper preserves IEEE state')
  model%n_components=3;model%noise_variance_init=[100._dp,100._dp,100._dp];model%max_iter=1
  model%rotation='varimax';call model%fit(a)
  call require(all(model%components_==0).and.model%n_rotation_iter_==100,'estimator uses Source zero-loading polar solve')
  cov=model%get_covariance();call require(all(shape(cov)==[3,3]),'rotated estimator covariance shape')
  print '(a)','LAPACK polar rotation, rank loss, scalar/zero cases and IEEE preservation: PASS'
end program
