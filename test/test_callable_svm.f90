program test_callable_svm
 use sklearn,only:dp,svr,nu_svr,one_class_svm,csr_matrix,csr_from_dense
 use sklearn_common,only:require
 use sklearn_libsvm_sparse,only:sparse_inner,svm_sorted
 use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
 implicit none
 type(svr)::r,pre,copy
 type(nu_svr)::nr,npre
 type(one_class_svm)::one,opre
 type(csr_matrix)::wide,wide_query
 real(dp)::x(12,2),query(3,2),target(12),weights(12)
 real(dp),allocatable::gram(:,:),qgram(:,:),actual(:),wanted(:)
 integer::i,calls,stage
 character(32)::mode
 do i=1,12
  x(i,:)=[sin(real(i,dp)),real(mod(i,4),dp)]
 end do
 target=x(:,1)+.1_dp*x(:,2);query=x([2,5,8],:)+.1_dp
 weights=1;weights([1,5])=0;stage=0;calls=0
 gram=matrix(x,x);qgram=matrix(query,x);calls=0
 call get_command_argument(1,mode)
 r%kernel='callable';r%kernel_function=>matrix;r%sparse_kernel_function=>sparse_matrix
 select case(trim(mode))
 case('missing_dense');nullify(r%kernel_function);call r%fit(x,target)
 case('missing_csr');nullify(r%sparse_kernel_function);call r%fit(csr_from_dense(x),target)
 case('shape_fit');stage=1;call r%fit(x,target)
 case('shape_query');call r%fit(x,target);stage=1;actual=r%predict(query)
 case('nan_fit');stage=2;call r%fit(csr_from_dense(x),target)
 case('nan_query');call r%fit(csr_from_dense(x),target);stage=2;actual=r%predict(csr_from_dense(query))
 end select
 pre%kernel='precomputed'
 call r%fit(x,target,weights);call pre%fit(gram,target,weights)
 call require(calls==1,'callback sees the entire training design exactly once')
 actual=r%predict(query);wanted=pre%predict(qgram)
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'dense callback uses compressed precomputed query columns')
 call require(r%gamma_==0.and.size(r%support_vectors_)==0,'callable kernel gamma and support-vector metadata')
 call require(all(r%support_==pre%support_).and.all(r%support_original_==pre%support_original_),'callback support mapping')
 copy=r;actual=copy%predict(query)
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'model assignment preserves callback and training inputs')
 call r%fit(csr_from_dense(x),target,weights);actual=r%predict(csr_from_dense(query))
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'CSR callback agrees with dense precomputed fit')
 call require(allocated(r%x_fit_csr_).and..not.allocated(r%x_fit_),'CSR callback does not retain a dense design')
 actual=r%predict(query)
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'dense query bridge to CSR callback')
 r%kernel='rbf';r%gamma=.4_dp;call r%fit(x,target)
 call require(.not.r%sparse_fit_.and.allocated(r%support_vectors_),'named-kernel refit resets callable sparse state')
 nr%kernel='callable';nr%kernel_function=>matrix;nr%sparse_kernel_function=>sparse_matrix
 npre%kernel='precomputed';nr%nu=.2_dp;npre%nu=.2_dp
 call nr%fit(csr_from_dense(x),target,weights);call npre%fit(gram,target,weights)
 actual=nr%predict(csr_from_dense(query));wanted=npre%predict(qgram)
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'NuSVR CSR callback prediction')
 call require(abs(nr%epsilon_-npre%epsilon_)<1.e-12_dp,'NuSVR callback epsilon state')
 wide=csr_from_dense(x);wide%n_cols=50000000
 wide_query=csr_from_dense(query);wide_query%n_cols=50000000
 do i=1,wide%n_rows
  if(wide%indptr(i+1)-wide%indptr(i)/=2)cycle
  wide%indices(wide%indptr(i):wide%indptr(i+1)-1)=wide%indices([wide%indptr(i)+1,wide%indptr(i)])
  wide%data(wide%indptr(i):wide%indptr(i+1)-1)=wide%data([wide%indptr(i)+1,wide%indptr(i)])
 end do
 call nr%fit(wide,target,weights);actual=nr%predict(wide_query)
 call require(nr%n_features_in_==50000000.and..not.allocated(nr%x_fit_),'wide callback keeps CSR design sparse')
 call require(all(nr%x_fit_csr_%indices==wide%indices).and.all(nr%x_fit_csr_%data==wide%data),'callback preserves original CSR storage')
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'wide CSR callback prediction')
 one%kernel='callable';one%kernel_function=>matrix;one%sparse_kernel_function=>sparse_matrix
 opre%kernel='precomputed';one%nu=.2_dp;opre%nu=.2_dp
 call one%fit(csr_from_dense(x),weights);call opre%fit(gram,weights)
 actual=one%score_samples(csr_from_dense(query));wanted=opre%score_samples(qgram)
 call require(maxval(abs(actual-wanted))<1.e-12_dp,'OneClassSVM callback raw scores')
 actual=one%decision_function(csr_from_dense(query))
 call require(maxval(abs(actual-(wanted-one%offset_)))<1.e-12_dp,'OneClassSVM callback offset identity')
 call require(all(one%fit_predict(x,weights)==opre%fit_predict(gram,weights)),'OneClassSVM callable fit_predict')
 print *,'Callable SVR/NuSVR/OneClassSVM dense and CSR lifecycle: PASS'
contains
 function matrix(a,b)result(k)
  real(dp),intent(in)::a(:,:),b(:,:)
  real(dp),allocatable::k(:,:)
  integer::j,i
  calls=calls+1
  allocate(k(size(a,1),size(b,1)))
  do j=1,size(b,1)
   do i=1,size(a,1)
    k(i,j)=exp(-.4_dp*sum((a(i,:)-b(j,:))**2))
   end do
  end do
  if(stage==1)k=k(:,:size(k,2)-1)
  if(stage==2)k(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
 function sparse_matrix(a,b)result(k)
  type(csr_matrix),intent(in)::a,b
  type(csr_matrix)::aa,bb
  real(dp),allocatable::k(:,:)
  integer::i,j
  calls=calls+1;aa=svm_sorted(a);bb=svm_sorted(b)
  allocate(k(a%n_rows,b%n_rows))
  do j=1,b%n_rows
   do i=1,a%n_rows
    k(i,j)=exp(-.4_dp*sparse_inner(aa,i,bb,j,.true.))
   end do
  end do
  if(stage==1)k=k(:,:size(k,2)-1)
  if(stage==2)k(1,1)=ieee_value(0._dp,ieee_quiet_nan)
 end function
end program
