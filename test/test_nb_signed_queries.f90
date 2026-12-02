program test_nb_signed_queries
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_naive_bayes,only:multinomial_nb,complement_nb
  implicit none
  type(multinomial_nb)::mn
  type(complement_nb)::cn
  class(multinomial_nb),allocatable::model
  type(csr_matrix)::sparse,raw,training
  real(dp)::a(4,2),q(3,2),expected_log(2,2),joint(3,2),prob(3,2),logp(3,2),data(15),shift
  integer::labels(4)=[-7,-7,11,11],kind,row,col,k,ptr(4)=[1,6,11,16],indices(15)
  integer::expected_labels(3),classes(2)=[-7,11]
  character(40)::scenario
  call get_command_argument(1,scenario)
  a(1,:)=[1._dp,0._dp];a(2,:)=[0._dp,2._dp];a(3,:)=[2._dp,1._dp];a(4,:)=[1._dp,3._dp]
  q(1,:)=[-1._dp,2._dp];q(2,:)=[3._dp,-2._dp];q(3,:)=[0._dp,-4._dp]
  sparse=csr_from_dense(q);training=csr_from_dense(a);mn%alpha=.4_dp;cn%alpha=.4_dp
  select case(trim(scenario))
  case('train_dense_mn')
    call mn%fit(q,[-7,11,11])
  case('train_sparse_mn')
    call mn%fit(sparse,[-7,11,11])
  case('train_dense_cn')
    call cn%fit(q,[-7,11,11])
  case('train_sparse_cn')
    call cn%fit(sparse,[-7,11,11])
  end select
  call require(len_trim(scenario)==0,'signed NB training guard was not reached')
  k=1
  do row=1,3
    do col=2,1,-1
      indices(k:k+1)=col;data(k:k+1)=[.25_dp*q(row,col),.75_dp*q(row,col)];k=k+2
    end do
    indices(k)=1;data(k)=0;k=k+1
  end do
  raw=csr_from_arrays(3,2,ptr,indices,data)
  do kind=0,1
    if(kind==0)then
      allocate(model,source=mn)
      expected_log(1,:)=log([1.4_dp,2.4_dp]/3.8_dp)
      expected_log(2,:)=log([3.4_dp,4.4_dp]/7.8_dp)
    else
      allocate(model,source=cn)
      expected_log(1,:)=-log([3.4_dp,4.4_dp]/7.8_dp)
      expected_log(2,:)=-log([1.4_dp,2.4_dp]/3.8_dp)
    end if
    call model%fit(training,labels)
    call require(maxval(abs(model%feature_log_prob_-expected_log))<1.e-14_dp,'analytic NB training counts')
    joint=matmul(q,transpose(expected_log))
    if(kind==0)joint=joint-log(2._dp)
    do row=1,3
      expected_labels(row)=classes(maxloc(joint(row,:),dim=1))
      shift=maxval(joint(row,:));prob(row,:)=exp(joint(row,:)-shift)
      prob(row,:)=prob(row,:)/sum(prob(row,:));logp(row,:)=log(prob(row,:))
    end do
    call require(maxval(abs(model%joint_log_likelihood(q)-joint))<1.e-13_dp,'signed dense NB joint likelihood')
    call require(maxval(abs(model%joint_log_likelihood(sparse)-joint))<1.e-13_dp,'signed CSR NB joint likelihood')
    call require(maxval(abs(model%joint_log_likelihood(raw)-joint))<1.e-13_dp,'signed raw CSR NB joint likelihood')
    call require(all(model%predict(q)==expected_labels).and.all(model%predict(raw)==expected_labels), &
      'signed NB labels follow analytic likelihood')
    call require(maxval(abs(model%predict_proba(q)-prob))<1.e-13_dp,'signed dense NB probabilities')
    call require(maxval(abs(model%predict_proba(raw)-prob))<1.e-13_dp,'signed raw CSR NB probabilities')
    call require(maxval(abs(model%predict_log_proba(raw)-logp))<1.e-13_dp,'signed CSR NB log probabilities')
    deallocate(model)
  end do
  call require(all(raw%data==data).and.all(raw%indices==indices).and.all(raw%indptr==ptr), &
    'signed NB queries preserve raw CSR storage')
  print *,'dense and CSR signed NB prediction: PASS'
end program
