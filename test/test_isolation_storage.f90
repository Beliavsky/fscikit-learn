program test_isolation_storage
 use sklearn_common,only:dp,require
 use sklearn_isolation_forest,only:isolation_forest
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use sklearn_legacy_rng,only:legacy_random_state
 use,intrinsic::iso_fortran_env,only:int64
 implicit none
 type(isolation_forest)::model
 type(csr_matrix)::a
 type(csc_matrix)::c
 type(legacy_random_state)::stream
 real(dp),allocatable::x(:,:),scores(:),again(:)
 integer,allocatable::labels(:)
 integer::i,j,form,n
 character(32)::mode,arg
 call get_command_argument(1,mode);call stream%seed(42)
 model%n_estimators=3;model%random_state=7
 if(mode=='memory')then
  call get_command_argument(2,arg);read(arg,*)form
  n=512;a%n_rows=n;a%n_cols=200000
  allocate(a%indptr(n+1),a%indices(3*n),a%data(3*n));a%indptr(1)=1
  do i=1,n
   a%indptr(i+1)=3*i+1;a%indices(3*i-2:3*i)=[1,50001,200000]
   a%data(3*i-2:3*i)=[sin(real(i,dp)),cos(.37_dp*i),real(i,dp)/n]
  end do
  model%max_samples=32;model%contamination=.2_dp
  if(form==1)then
   labels=model%fit_predict(a,random_state=stream);scores=model%score_samples(a)
  else
   c=csc_from_csr(a);labels=model%fit_predict(c,random_state=stream);scores=model%score_samples(c)
  end if
  call require(size(scores)==n.and.all(abs(labels)==1),'wide sparse IsolationForest predictions')
  print *,'dense_input_bytes',int(n,int64)*a%n_cols*8
  print *,'Wide sparse IsolationForest: PASS'
  stop
 end if
 allocate(x(31,4))
 do j=1,4
  do i=1,31
   x(i,j)=sin(real(i*j,dp));if(mod(i+j,3)==0)x(i,j)=0
  end do
 end do
 a=csr_from_dense(x);c=csc_from_csr(a)
 model%max_features=2;model%max_samples=17;model%contamination=.2_dp
 labels=model%fit_predict(a,random_state=stream)
 scores=model%score_samples(a);again=model%score_samples(c)
 call require(all(scores==again),'CSR/CSC scoring agrees for the same sparse values')
 call require(all(model%predict(c)==labels),'CSC predict agrees with CSR fit_predict')
 model%warm_start=.true.;model%n_estimators=5
 call model%fit(c,random_state=stream);scores=model%decision_function(c)
 call require(all(scores==model%decision_function(a)),'mixed sparse warm fit query methods')
 model%warm_start=.false.;call model%fit(c)
 call require(model%n_estimators_==5.and.model%n_features_in_==4,'CSC scalar fit')
 print *,'IsolationForest sparse fitting, CSC queries, warm starts and streams: PASS'
end program
