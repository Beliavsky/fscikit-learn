program test_svm_iteration_controls
 use sklearn_common,only:dp,require
 use sklearn_svm,only:svc,nu_svc,svr,nu_svr,one_class_svm
 use sklearn_sparse,only:csr_from_dense
 implicit none
 type(svc)::c,capped
 type(nu_svc)::nu
 type(svr)::r
 type(nu_svr)::nr
 type(one_class_svm)::one
 real(dp)::x(18,3),target(18),query(4,3),weights(18)
 real(dp),allocatable::before(:,:),after(:,:),prediction(:)
 integer::y(18),i
 character(32)::mode
 do i=1,18
  y(i)=mod(i,3)*7-5
  x(i,:)=[real(mod(i,3),dp),sin(real(i,dp)),cos(real(i,dp))]
  target(i)=sin(real(i,dp)/3)+x(i,1)/5
 end do
 query=x([1,4,9,15],:)+.1_dp
 call get_command_argument(1,mode)
 select case(trim(mode))
 case('svc_negative');c%max_iter=-2;call c%fit(x,y)
 case('nu_negative');nu%max_iter=-2;call nu%fit(x,y)
 case('svr_negative');r%max_iter=-2;call r%fit(x,target)
 case('nusvr_negative');nr%max_iter=-2;call nr%fit(x,target)
 case('one_negative');one%max_iter=-2;call one%fit(x)
 end select
 call require(c%max_iter==-1.and.nu%max_iter==-1.and.r%max_iter==-1.and. &
  nr%max_iter==-1.and.one%max_iter==-1,'kernel SVM unlimited iteration defaults')
 c%gamma=.4_dp;c%tol=1.e-6_dp;call c%fit(x,y);before=c%decision_function(query)
 call require(c%fit_status_==0.and.c%converged_,'unlimited SVC convergence')
 capped=c;capped%max_iter=10000;call capped%fit(x,y);after=capped%decision_function(query)
 call require(all(before==after).and.all(c%n_iter_per_pair_==capped%n_iter_per_pair_),'unlimited and nonbinding cap agree')
 c%max_iter=0;call c%fit(x,y)
 call require(c%fit_status_==1.and.all(c%n_iter_per_pair_==0).and.size(c%support_)==0,'zero-iteration SVC state resets')
 call require(all(c%predict(query)==maxval(y)),'zero-margin SVC voting selects last class')
 c%break_ties=.true.
 call require(all(c%predict(query)==minval(y)),'zero-margin SVC OVR tie breaking')
 c%break_ties=.false.;c%probability=.true.;call c%fit(csr_from_dense(x),y)
 call require(size(c%dual_coef_,1)==1.and.size(c%dual_coef_,2)==0,'Source empty CSR SVC coefficient shape')
 before=c%predict_proba(csr_from_dense(query))
 call require(maxval(abs(sum(before,dim=2)-1))<1.e-12_dp,'zero-iteration probability lifecycle')
 nu%gamma=.4_dp;nu%nu=.2_dp;nu%max_iter=0;call nu%fit(x,y)
 call require(nu%fit_status_==1.and.all(nu%n_iter_==0),'zero-iteration NuSVC metadata')
 nu%max_iter=-1;call nu%fit(csr_from_dense(x),y)
 call require(nu%converged_.and.nu%fit_status_==0,'unlimited CSR NuSVC')
 r%gamma=.4_dp;r%max_iter=0;call r%fit(x,target)
 call require(r%n_iter_==0.and.r%fit_status_==1.and.size(r%support_)==0,'zero-iteration SVR state')
 r%max_iter=-1;call r%fit(csr_from_dense(x),target)
 call require(r%converged_.and.r%fit_status_==0,'unlimited CSR SVR')
 nr%gamma=.4_dp;nr%max_iter=0;call nr%fit(x,target)
 call require(nr%n_iter_==0.and.nr%fit_status_==1,'zero-iteration NuSVR state')
 nr%max_iter=-1;call nr%fit(csr_from_dense(x),target)
 call require(nr%converged_.and.nr%fit_status_==0,'unlimited CSR NuSVR')
 one%gamma=.4_dp;one%max_iter=0;call one%fit(x)
 call require(one%n_iter_==0.and.one%fit_status_==1,'zero-iteration OneClassSVM state')
 one%max_iter=-1;call one%fit(csr_from_dense(x));prediction=one%decision_function(csr_from_dense(query))
 call require(one%converged_.and.one%fit_status_==0.and.size(prediction)==4,'unlimited CSR OneClassSVM')
 weights=1;weights(1)=0;call r%fit(x,target,weights)
 call require(r%n_features_in_==3.and.all(r%support_original_>1),'regression feature metadata and original support rows')
 do i=1,size(r%support_)
  call require(r%support_(i)==r%support_original_(i)-1,'dense regression support uses compressed positions')
  call require(all(r%support_vectors_(i,:)==x(r%support_original_(i),:)),'support vectors retain original observations')
 end do
 print *,'SVM iteration controls: unlimited defaults, initialization-only fits, finite caps and refits: PASS'
end program
