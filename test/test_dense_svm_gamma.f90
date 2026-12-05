program test_dense_svm_gamma
 use sklearn_common,only:dp,require
 use sklearn_libsvm_sparse,only:libsvm_dense_scale_gamma
 use sklearn_svm,only:svc,nu_svc,svr,nu_svr,one_class_svm
 use,intrinsic::ieee_exceptions
 implicit none
 type(svc)::classification
 type(nu_svc)::nu_classification
 type(svr)::regression
 type(nu_svr)::nu_regression
 type(one_class_svm)::outliers
 real(dp)::x(9,2),before(9,2),response(9),gamma
 real(dp),allocatable::large_x(:,:),gram(:,:)
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i,j,mode_id
 character(32)::mode
 x(:,1)=[-2._dp,-1.5_dp,-1._dp,0._dp,.2_dp,.5_dp,1._dp,1.5_dp,2._dp];x(:,2)=[(real(mod(i,3),dp),i=1,9)]
 before=x;call get_command_argument(1,mode)
 select case(trim(mode))
 case('svc_empty');call classification%fit(x(:0,:),[integer::])
 case('nusvc_empty');call nu_classification%fit(x(:0,:),[integer::])
 case('svr_empty');call regression%fit(x(:0,:),[real(dp)::])
 case('nusvr_empty');call nu_regression%fit(x(:0,:),[real(dp)::])
 case('oneclass_empty');call outliers%fit(x(:0,:))
 end select
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 gamma=libsvm_dense_scale_gamma(x)
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'dense SVM gamma preserves complete IEEE state');call ieee_set_status(status)
 call require(all(x==before),'dense gamma leaves caller data unchanged')
 call classification%fit(x,[0,0,0,0,1,1,1,1,1]);nu_classification%nu=.35_dp;call nu_classification%fit(x,[0,0,0,0,1,1,1,1,1])
 response=[(sin(real(i,dp)),i=1,9)]
 call regression%fit(x,response);nu_regression%nu=.35_dp;call nu_regression%fit(x,response);call outliers%fit(x)
 call require(classification%gamma_==gamma.and.nu_classification%gamma_==gamma,'dense classifiers share Source gamma')
 call require(regression%gamma_==gamma.and.nu_regression%gamma_==gamma.and.outliers%gamma_==gamma,'dense regression and outlier SVMs share Source gamma')
 classification%gamma=.125_dp;call classification%fit(x,[0,0,0,0,1,1,1,1,1]);call require(classification%gamma_==.125_dp,'explicit gamma unchanged')
 classification%gamma=-1;classification%gamma_rule='auto';call classification%fit(x,[0,0,0,0,1,1,1,1,1]);call require(classification%gamma_==.5_dp,'automatic gamma unchanged')
 gram=matmul(x,transpose(x));regression%kernel='precomputed';call regression%fit(gram,response);call require(regression%gamma_==0,'precomputed gamma bypasses variance')
 allocate(large_x(17,700000))
 do j=1,size(large_x,2)
  do i=1,size(large_x,1)
   large_x(i,j)=real(mod(i+3*j,17),dp)
  end do
 end do
 gamma=libsvm_dense_scale_gamma(large_x)
 call require(gamma==1._dp/(700000._dp*24._dp),'large C-order population variance without full-sized temporary')
 print *,'Dense SVM gamma: C-order buffered variance, IEEE, five estimators and bounded workspace: PASS'
end program
