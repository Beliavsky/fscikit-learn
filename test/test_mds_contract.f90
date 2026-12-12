program test_mds_contract
 use sklearn_common,only:dp,require
 use sklearn_mds,only:mds
 use sklearn_smacof,only:smacof,smacof_result
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_positive_inf
 use,intrinsic::ieee_exceptions
 implicit none
 type(mds)::model
 type(smacof_result)::reference
 real(dp)::d(3,3),initial(3,1),one(1,1),features(1,3)
 real(dp),allocatable::z(:,:)
 logical::modes(size(ieee_all)),flags(size(ieee_all)),after_modes(size(ieee_all)),after_flags(size(ieee_all))
 integer::i,k
 character(30)::arg
 call get_command_argument(1,arg)
 model%dissimilarity='precomputed';model%n_init=1;model%max_iter=5;model%random_state=0
 d=reshape([0._dp,1._dp,3._dp,1._dp,0._dp,2._dp,3._dp,2._dp,0._dp],[3,3]);initial(:,1)=[-1._dp,0._dp,1._dp]
 select case(arg)
 case('asymmetry');d(1,2)=4;z=model%fit_transform(d);error stop 'symmetry guard missed'
 case('shape');z=model%fit_transform(d(:,:2));error stop 'square guard missed'
 case('seed_zero');d=0;model%random_state=-1;z=model%fit_transform(d);error stop 'zero-distance seed guard missed'
 case('infinite_eps');model%eps=ieee_value(0._dp,ieee_positive_inf);z=model%fit_transform(d);error stop 'eps guard missed'
 case('smacof_infinite_eps');reference=smacof(d,eps=ieee_value(0._dp,ieee_positive_inf));error stop 'SMACOF eps guard missed'
 case('init_shape');z=model%fit_transform(d,initial(:2,:));error stop 'init shape guard missed'
 case('nonmetric_zero');d=0;model%metric=.false.;z=model%fit_transform(d);error stop 'nonmetric zero guard missed'
 end select
 do k=1,3
  d=reshape([0._dp,1._dp,3._dp,1._dp,0._dp,2._dp,3._dp,2._dp,0._dp],[3,3])
  if(k==1)d=-d
  if(k==2)then
   do i=1,3
    d(i,i)=.25_dp
   end do
  end if
  if(k==3)d(1,2)=d(1,2)+1.e-7_dp
  z=model%fit_transform(d,initial)
  reference=smacof(d,n_components=2,n_init=1,max_iter=5,random_state=0,init=initial)
  call require(all(z==reference%embedding).and.model%stress_==reference%stress,'MDS precomputed input uses Source SMACOF contract')
  call require(all(model%dissimilarity_matrix_==d).and.model%n_features_in_==3,'MDS retains exact precomputed input and width')
 end do
 d=0;model%n_init=3;model%max_iter=7
 call ieee_get_halting_mode(ieee_all,modes);call ieee_get_flag(ieee_all,flags)
 z=model%fit_transform(d)
 call ieee_get_halting_mode(ieee_all,after_modes);call ieee_get_flag(ieee_all,after_flags)
 call require(all(modes.eqv.after_modes).and.all(flags.eqv.after_flags),'zero MDS preserves IEEE state')
 call require(all(z==0).and.model%stress_==0.and.model%n_iter_==7.and..not.model%converged_,'zero MDS preserves Source iteration behavior')
 one=0;z=model%fit_transform(one)
 call require(all(shape(z)==[1,2]).and.model%n_iter_==7.and.all(z==0),'one-sample precomputed MDS')
 features(1,:)=[1._dp,2._dp,3._dp];model%dissimilarity='euclidean';z=model%fit_transform(features)
 call require(model%n_features_in_==3.and.model%n_iter_==7.and.all(z==0),'one-sample Euclidean MDS feature metadata')
 print *,'MDS precomputed and degenerate contracts passed'
end program
