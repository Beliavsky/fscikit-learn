program test_sgd_defaults
 use sklearn_common,only:dp,require
 use sklearn_sgd,only:sgd_regressor,sgd_classifier
 use sklearn_sgd_clone,only:clone_sgd_parameters
 implicit none
 type(sgd_regressor)::r,rcopy
 type(sgd_classifier)::c,ccopy
 real(dp)::x(8,2),y(8)
 integer::labels(8)
 character(16)::mode
 call require(r%shuffle.and.c%shuffle,'Source SGD default shuffle')
 call require(c%learning_rate=='optimal'.and.c%eta0==0.and.c%power_t==.5_dp,'Source classifier schedule defaults')
 call require(r%learning_rate=='invscaling'.and.r%eta0==.01_dp.and.r%power_t==.25_dp,'Source regressor schedule defaults')
 x=reshape([-0.40000000000000002_dp,0.10000000000000001_dp,0.5_dp,-0.20000000000000001_dp,0.29999999999999999_dp,-0.5_dp,0.20000000000000001_dp,0.40000000000000002_dp,0.20000000000000001_dp,-0.29999999999999999_dp,0.40000000000000002_dp,-0.10000000000000001_dp,0.10000000000000001_dp,-0.40000000000000002_dp,0.5_dp,-0.20000000000000001_dp],[8,2]);y=.3_dp+1.4_dp*x(:,1)-.7_dp*x(:,2)
 labels=[-7,11,-7,11,-7,11,-7,11];r%random_state=17;c%random_state=17
 call get_command_argument(1,mode)
 if(len_trim(mode)>0)then
  c%learning_rate=mode;call c%fit(x,labels);error stop 'zero default step size accepted'
 endif
 call r%fit(x,y);call c%fit(x,labels)
 call require(maxval(abs(r%coef_-[0.11969984897943313_dp,-0.0010204908741949267_dp]))<1.e-11_dp,'default regression Source coefficients')
 call require(abs(r%intercept_-0.19634647001278477_dp)<1.e-11_dp.and.r%n_iter_==31,'default regression convergence')
 call require(maxval(abs(c%coef_(1,:)-[-4.7036688617121323_dp,-15.992474129821248_dp]))<1.e-11_dp,'default classification Source coefficients')
 call require(abs(c%intercept_(1)--0.010263595105174161_dp)<1.e-11_dp.and.c%n_iter_==8,'default classification convergence')
 rcopy=clone_sgd_parameters(r);ccopy=clone_sgd_parameters(c)
 call require(.not.allocated(rcopy%coef_).and..not.allocated(ccopy%coef_),'default clones discard learned state')
 call require(rcopy%shuffle.and.ccopy%shuffle.and.ccopy%learning_rate=='optimal'.and.ccopy%eta0==0,'clones preserve Source defaults')
 print *,'SGD Source constructor defaults: PASS'
end program
