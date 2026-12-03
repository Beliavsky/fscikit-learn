program test_dummy_sparse
  use sklearn_dummy,only:dummy_classifier,dummy_probability
  use sklearn_sparse,only:csr_matrix,csr_from_arrays,csr_from_dense
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan
  implicit none
  type(dummy_classifier)::model,copy
  type(dummy_probability),allocatable::proba(:)
  type(csr_matrix)::target,pred
  integer,allocatable::labels(:,:)
  real(dp)::x(5,0),query(10,0)
  real(dp),allocatable::wide_x(:,:)
  character(30)::mode
  call get_command_argument(1,mode)
  target=csr_from_arrays(5,2,[1,2,3,4,4,4],[1,1,2],[-2._dp,-2._dp,7._dp])
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');pred=model%predict_csr(query)
    case('fractional');target%data=.5_dp;call model%fit(x,target)
    case('bad_index');target%indices(1)=3;call model%fit(x,target)
    case('weight_size');call model%fit(x,target,[1._dp])
    case('constant');model%strategy='constant';model%constant_values=[99,99];call model%fit(x,target)
    case('seed');model%random_state=-1;call model%fit(x,target)
    case('late_seed');call model%fit(x,target);model%random_state=-1;pred=model%predict_csr(query)
    end select
    error stop 'guard unexpectedly returned'
  end if
  call model%fit(x,target)
  call require(model%sparse_output_,'CSR targets choose sparse prediction')
  call require(all(model%distributions_(1)%classes==[0,-2]),'raw sparse zero inserted before negative classes')
  call require(all(abs(model%distributions_(1)%prior-[.6_dp,.4_dp])<1.e-15_dp),'sparse implicit zero priors')
  pred=model%predict_csr(query);labels=model%predict_multi(query)
  call require(pred%nnz()==0.and.all(labels==0),'sparse majority uses class index zero')
  call model%fit(x,target,[1._dp,1._dp,0._dp,0._dp,0._dp])
  labels=model%predict_multi(query)
  call require(all(labels(:,1)==1),'source sparse majority index differs from negative class label')
  model%strategy='stratified';model%random_state=42;call model%fit(x,target)
  pred=model%predict_csr(query);labels=model%predict_multi(query)
  call require(count(labels(:,1)/=0)==4.and.count(labels(:,2)/=0)==1, &
    'sparse stratified prediction fixes truncated nonzero counts')
  call require(all(labels==int(pred%to_dense())),'dense view matches sparse sampler')
  copy=model;model%strategy='uniform';call model%fit(x,target)
  call require(.not.model%sparse_output_.and.copy%sparse_output_,'uniform CSR fit densifies; snapshot retains format')
  labels=model%predict_multi(query)
  call require(all(labels(:,1)==0.or.labels(:,1)==-2),'uniform dense fallback predicts actual labels')
  model=copy;call model%fit(x,spread(1,1,5))
  call require(.not.model%sparse_output_,'dense refit resets sparse flag')
  call require(all(target%data==[-2._dp,-2._dp,7._dp]),'CSR target values preserved')
  target=csr_from_dense(spread([0._dp,0._dp,0._dp,0._dp,0._dp],2,2))
  model%strategy='prior';call model%fit(x,target,[.1_dp,.1_dp,.1_dp,.1_dp,.1_dp])
  call require(all(ieee_is_nan(model%class_prior_)),'source empty bincount truncates fractional zero mass to integer')
  target=csr_from_dense(spread([7._dp,7._dp,7._dp,7._dp,7._dp],2,2))
  model%strategy='stratified';call model%fit(x,target)
  pred=model%predict_csr(query);labels=model%predict_multi(query)
  call require(all(labels==7).and.all(int(pred%to_dense())==labels),'repeated sparse stratified calls agree')
  call require(size(model%distributions_(1)%classes)==1.and.model%distributions_(1)%classes(1)==7, &
    'native query owns fitted classes instead of source zero-insertion mutation')
  ! A dense target workspace for this shape would require 80 GB.
  allocate(wide_x(1000000,0));target%n_rows=1000000;target%n_cols=10000
  target%indptr=spread(1,1,1000001);target%indices=[integer::];target%data=[real(dp)::]
  model%strategy='prior';call model%fit(wide_x,target);pred=model%predict_csr(query)
  call require(pred%n_rows==10.and.pred%n_cols==10000.and.pred%nnz()==0,'wide empty CSR targets stay sparse')
  print *, 'Sparse DummyClassifier tests passed'
end program
