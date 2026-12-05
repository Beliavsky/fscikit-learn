program test_sparse_svm_gamma
 use sklearn_common,only:dp,require
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_libsvm_sparse,only:libsvm_scale_gamma
 use sklearn_svm,only:svc,nu_svc,svr,nu_svr,one_class_svm
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(csr_matrix)::x,wide
 type(svc)::classification
 type(nu_svc)::nu_classification
 type(svr)::regression
 type(nu_svr)::nu_regression
 type(one_class_svm)::outliers
 real(dp)::constant(257,17),response(12),gamma
 type(ieee_status_type)::status
 logical::f0(size(ieee_all)),f1(size(ieee_all)),h0(size(ieee_all)),h1(size(ieee_all))
 integer::i,j,k
 character(32)::mode
 call get_command_argument(1,mode);constant=3.25_dp;x=csr_from_dense(constant)
 select case(trim(mode))
 case('svc_negative');call classification%fit(x,[(mod(i,2),i=1,257)])
 case('nusvc_negative');nu_classification%nu=.35_dp;call nu_classification%fit(x,[(mod(i,2),i=1,257)])
 case('svr_negative');call regression%fit(x,[(real(i,dp),i=1,257)])
 case('nusvr_negative');call nu_regression%fit(x,[(real(i,dp),i=1,257)])
 case('oneclass_negative');call outliers%fit(x)
 end select
 call ieee_get_status(status);call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
 call ieee_get_flag(ieee_all,f0);call ieee_get_halting_mode(ieee_all,h0)
 gamma=libsvm_scale_gamma(x)
 call require(transfer(gamma,0_int64)==int(z'C28E1E1E1E1E1E1E',int64),'Source scalar pow and negative roundoff variance')
 call ieee_get_flag(ieee_all,f1);call ieee_get_halting_mode(ieee_all,h1)
 call require(all(f0.eqv.f1).and.all(h0.eqv.h1),'sparse SVM gamma preserves complete IEEE status');call ieee_set_status(status)
 x%n_rows=7;x%n_cols=17;x%indptr=[(1+(i-1)*51,i=1,8)]
 x%indices=[(1,i=1,357)];x%data=spread(0._dp,1,357);k=0
 do i=1,7
  do j=17,1,-1
   x%indices(k+1:k+3)=j;x%data(k+1:k+3)=[.8125_dp,2.4375_dp,0._dp];k=k+3
  end do
 end do
 gamma=libsvm_scale_gamma(x)
 call require(transfer(gamma,0_int64)==int(z'4298181818181818',int64),'Source raw duplicate mean and scalar pow')
 wide%n_rows=12;wide%n_cols=50000000;wide%indptr=[(1+2*(i-1),i=1,13)]
 wide%indices=[(1+mod(i,2)*49999999,i=1,24)];wide%data=[(real(i,dp)/24,i=1,24)]
 gamma=libsvm_scale_gamma(wide)
 call classification%fit(wide,[(mod(i,2),i=1,12)])
 nu_classification%nu=.35_dp;call nu_classification%fit(wide,[(mod(i,2),i=1,12)])
 response=[(sin(real(i,dp)),i=1,12)]
 call regression%fit(wide,response);nu_regression%nu=.35_dp;call nu_regression%fit(wide,response);call outliers%fit(wide)
 call require(classification%gamma_==gamma.and.nu_classification%gamma_==gamma,'SVC and NuSVC use shared Source gamma')
 call require(regression%gamma_==gamma.and.nu_regression%gamma_==gamma.and.outliers%gamma_==gamma,'regression and one-class SVM use shared Source gamma')
 call require(.not.allocated(classification%x_fit_).and..not.allocated(nu_classification%support_vectors_), 'wide sparse models do not retain dense features')
 print *,'Sparse SVM gamma: exact reductions, duplicates, IEEE, five estimators and wide sparse lifecycle: PASS'
end program
