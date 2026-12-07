program test_multioutput_bases
 use sklearn_common,only:dp,require
 use sklearn_linear_model,only:elastic_net,lasso
 use sklearn_svm,only:svr
 use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
 use sklearn_multioutput,only:multi_output_regressor,regressor_chain
 implicit none
 type(elastic_net)::base,direct
 type(svr)::kernel_model
 type(multi_output_regressor)::model,owned
 type(regressor_chain)::chain
 type(csr_matrix)::sparse,large
 real(dp)::x(18,3),y(18,2),w(18)
 real(dp),allocatable::prediction(:,:),saved(:,:),data(:),targets(:,:)
 integer,allocatable::ptr(:),col(:)
 integer::i,j
 character(32)::mode
 call get_command_argument(1,mode)
 if(trim(mode)=='memory')then
  allocate(ptr(13),col(24),data(24),targets(12,2));ptr=[(2*i+1,i=0,12)]
  do i=1,12
   col(2*i-1:2*i)=[1,1000000000];data(2*i-1:2*i)=[real(mod(i,7),dp),real(mod(i,5),dp)]
   targets(i,:)=[data(2*i-1)-data(2*i),data(2*i-1)+data(2*i)]
  end do
  large=csr_from_arrays(12,1000000000,ptr,col,data);kernel_model%gamma=.3_dp;kernel_model%max_iter=1
  call model%fit(large,targets,kernel_model);prediction=model%predict(large)
  call require(all(shape(prediction)==[12,2]),'wide independent SVM shape')
  call chain%fit(large,targets,kernel_model);prediction=chain%predict(large)
  call require(all(shape(prediction)==[12,2]),'wide SVM chain shape')
  print *,'multioutput bases memory PASS';stop
 end if
 do i=1,18
  x(i,:)=[sin(real(i,dp)),cos(.3_dp*i),real(mod(i,5),dp)]
 end do
 y(:,1)=2*x(:,1)-x(:,2);y(:,2)=x(:,1)+.3_dp*x(:,3);w=1;w(:2)=0;sparse=csr_from_dense(x)
 base%alpha=.03_dp;base%l1_ratio=.4_dp;base%max_iter=2;base%warm_start=.true.;base%tol=1.e-10_dp
 direct=base;call base%fit(x,2*y(:,1)+1,w)
 if(trim(mode)=='partial')then
  call model%partial_fit(x,y,base,w);error stop 'expected non-streaming rejection'
 end if
 call model%fit(sparse,y,base,w);prediction=model%predict(x)
 do j=1,2
  call direct%fit(sparse,y(:,j),w)
  call require(maxval(abs(prediction(:,j)-direct%predict(x)))<1.e-13_dp,'cold independent coordinate head')
  direct=elastic_net();direct%alpha=.03_dp;direct%l1_ratio=.4_dp;direct%max_iter=2;direct%warm_start=.true.;direct%tol=1.e-10_dp
 end do
 owned=model;saved=prediction;call model%fit(x,2*y,base,w)
 call require(all(owned%predict(x)==saved),'owned independent model copy')
 chain%order=[2,1];chain%cv=3;call chain%fit(sparse,y,base,w);prediction=chain%predict(x)
 call require(all(shape(prediction)==shape(y)),'coordinate chain CV and cross-storage query')
 call require(all(chain%order_==[2,1]),'chain target order')
 kernel_model%gamma=.3_dp;call model%fit(sparse,y,kernel_model,w)
 call require(all(shape(model%predict(x))==shape(y)),'independent SVM wrapper')
 print *,'multioutput bases PASS'
end program
