program test_gp_multioutput
 use sklearn,only:dp,gaussian_process_regressor,gaussian_process_classifier,multi_output_regressor, &
  multi_output_classifier,regressor_chain,classifier_chain,multioutput_probability,csr_from_dense
 use sklearn_common,only:require
 use sklearn_gp_clone,only:clone_gp_parameters
 implicit none
 type(gaussian_process_regressor)::gpr,direct_r
 type(gaussian_process_classifier)::gpc,direct_c
 type(multi_output_regressor)::reg,owned
 type(multi_output_classifier)::clf
 type(regressor_chain)::rchain
 type(classifier_chain)::cchain
 type(multioutput_probability),allocatable::prob(:)
 real(dp)::x(36,3),y(36,3),w(36)
 integer::labels(36,3),binary(36,3),i,j
 real(dp),allocatable::pred(:,:),saved(:,:),before(:,:)
 integer,allocatable::classified(:,:)
 character(32)::mode
 ! Preserve this fixture's optimizer configuration.
 direct_c%optimizer='none'
 direct_r%optimizer='none'
 gpc%optimizer='none'
 gpr%optimizer='none'
 do i=1,36
  x(i,:)=[sin(.7_dp*i),cos(.31_dp*i),sin(.23_dp*i)]
  y(i,:)=[sin(x(i,1))+.3_dp*x(i,2),x(i,2)-x(i,3),7._dp]
  labels(i,:)=[mod(i,2)*9-7,mod(i,3)*4+1,mod(i/2,2)*5-3]
  binary(i,:)=mod([i,i/2,i/3],2);w(i)=1+.1_dp*mod(i,4)
 enddo
 call get_command_argument(1,mode)
 select case(mode)
 case('weights_r');call reg%fit(x,y,gpr,w);error stop 'GPR weights accepted'
 case('weights_c');call clf%fit(x,labels,gpc,w);error stop 'GPC weights accepted'
 case('partial_r');call reg%partial_fit(x,y,gpr);error stop 'GPR partial_fit accepted'
 case('partial_c');call clf%partial_fit(x,labels,gpc);error stop 'GPC partial_fit accepted'
 case('sparse_r');call reg%fit(csr_from_dense(x),y,gpr);error stop 'GPR CSR accepted'
 case('sparse_c');call clf%fit(csr_from_dense(x),labels,gpc);error stop 'GPC CSR accepted'
 case('chain_method')
  cchain%chain_method='predict_log_proba';call cchain%fit(x,binary,gpc);error stop 'GPC log response accepted'
 end select
 gpr%normalize_y=.true.;gpr%alpha=.1_dp;call gpr%fit(x,2*y(:,1)+1)
 gpc%warm_start=.true.;call gpc%fit(x,labels(:,1));before=gpc%predict_proba(x)
 call reg%fit(x,y,gpr);pred=reg%predict(x);saved=pred;owned=reg
 do j=1,3
  direct_r=clone_gp_parameters(gpr);call direct_r%fit(x,y(:,j))
  call require(all(pred(:,j)==direct_r%predict(x)),'independent GPR heads match cold direct fits')
 enddo
 call reg%fit(x,2*y,gpr)
 call require(all(owned%predict(x)==saved),'owned independent GPR fit state')
 call clf%fit(x,labels,gpc);classified=clf%predict(x);prob=clf%predict_proba(x)
 do j=1,3
  direct_c=clone_gp_parameters(gpc);call direct_c%fit(x,labels(:,j))
  call require(all(classified(:,j)==direct_c%predict(x)),'independent GPC labels')
  call require(all(prob(j)%classes==direct_c%classes_),'independent GPC class labels')
  call require(all(prob(j)%values==direct_c%predict_proba(x)),'independent GPC probabilities')
 enddo
 rchain%order=[3,1,2];rchain%cv=3;call rchain%fit(x,y,gpr);pred=rchain%predict(x)
 call require(all(shape(pred)==[36,3]).and.all(rchain%order_==[3,1,2]),'GPR chain CV and output order')
 cchain%order=[3,1,2];cchain%cv=3
 cchain%chain_methods=[character(20)::'decision_function','predict_log_proba','predict_proba','predict']
 call cchain%fit(x,binary,gpc);classified=cchain%predict(x);pred=cchain%predict_proba(x)
 call require(cchain%chain_method_=='predict_proba','GPC chain response preference skips unavailable methods')
 call require(all(shape(classified)==[36,3]).and.all(pred>=0).and.all(pred<=1),'GPC chain CV responses')
 call require(all(gpc%predict_proba(x)==before),'multioutput and chain fits preserve GPC caller')
 print *,'Gaussian-process multioutput and chains: PASS'
end program
