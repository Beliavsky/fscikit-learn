program test_nb_signed
  use sklearn_common,only:dp,require
  use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_is_finite,ieee_value,ieee_quiet_nan,ieee_positive_inf
  implicit none
  type(multinomial_nb)::mn
  type(bernoulli_nb)::bn
  type(complement_nb)::cn
  class(multinomial_nb),allocatable::wide
  type(csr_matrix)::sparse
  real(dp)::x(4,2),weights(4),pair(2,2),v
  real(dp),allocatable::data(:),mass(:),probability(:,:)
  integer,allocatable::ptr(:),columns(:),labels(:)
  integer::i,kind
  integer::y(4)
  character(32)::mode
  call get_command_argument(1,mode)
  if(trim(mode)=='memory')then
    allocate(ptr(257),columns(512),data(512),mass(256),labels(256))
    do i=1,256
      ptr(i)=2*i-1;columns(2*i-1:2*i)=[i,500000];data(2*i-1:2*i)=[.5_dp,1._dp]
      mass(i)=merge(1._dp,-.5_dp,mod(i,2)==1);labels(i)=merge(-2,7,mod(i,2)==1)
    end do
    ptr(257)=513
    sparse%n_rows=256;sparse%n_cols=500000;sparse%indptr=ptr;sparse%indices=columns;sparse%data=data
    do kind=0,2
      select case(kind)
      case(0);allocate(multinomial_nb::wide)
      case(1);allocate(bernoulli_nb::wide)
      case(2);allocate(complement_nb::wide)
      end select
      call wide%fit(sparse,labels,mass)
      call wide%partial_fit(sparse,labels,sample_weight=-mass)
      call require(all(wide%class_count_==0).and.all(wide%feature_count_==0),'wide signed NB cancellation')
      call wide%partial_fit(sparse,labels,sample_weight=.5_dp*mass)
      probability=wide%predict_proba(sparse)
      call require(wide%n_features_in_==500000.and.all(shape(probability)==[256,2]),'wide signed NB shape')
      call require(all(wide%class_count_==[64._dp,-32._dp]),'wide signed NB class counts')
      deallocate(wide)
    end do
    print *,'Wide CSR signed discrete NB: PASS';stop
  end if
  x(1,:)=[2._dp,0._dp];x(2,:)=[0._dp,2._dp];x(3,:)=[1._dp,1._dp];x(4,:)=[3._dp,1._dp]
  y=[-2,-2,7,7];weights=[2._dp,-.25_dp,2._dp,-.25_dp];sparse=csr_from_dense(x)
  select case(trim(mode))
  case('nan_weight');weights(1)=ieee_value(0._dp,ieee_quiet_nan);call mn%fit(x,y,weights)
  case('inf_weight');weights(1)=ieee_value(0._dp,ieee_positive_inf);call cn%fit(sparse,y,weights)
  case('score_zero');call mn%fit(x,y);v=mn%score(x,y,[1._dp,-1._dp,1._dp,-1._dp])
  case('negative_product');x(1,1)=huge(1._dp);weights(1)=-2;call mn%fit(x,y,weights)
  end select
  call require(len_trim(mode)==0,'signed NB guard unexpectedly accepted')
  call mn%fit(x,y,weights)
  call require(all(mn%class_count_==1.75_dp),'signed NB class counts')
  call require(all(mn%feature_count_(1,:)==[4._dp,-.5_dp]),'signed NB first class features')
  call require(all(mn%feature_count_(2,:)==[1.25_dp,1.75_dp]),'signed NB second class features')
  call require(maxval(abs(mn%feature_log_prob_(1,:)-log([5._dp,.5_dp]/5.5_dp)))<1.e-14_dp,'signed smoothing')
  call require(abs(mn%score(x,y,weights)-mn%score(sparse,y,weights))<1.e-14_dp,'signed weighted score representations')
  pair(1,:)=[1._dp,0._dp];pair(2,:)=[0._dp,1._dp];mn%alpha=0
  call mn%fit(pair,[-2,-2],[1._dp,-1._dp])
  call require(.not.ieee_is_finite(mn%feature_log_prob_(1,1)).and.mn%feature_log_prob_(1,1)>0,'zero-total positive infinity')
  call require(ieee_is_nan(mn%feature_log_prob_(1,2)).and.ieee_is_nan(mn%class_log_prior_(1)),'zero-total undefined logs')
  call bn%fit(sparse,y,-abs(weights));call require(all(ieee_is_nan(bn%class_log_prior_)),'negative Bernoulli prior')
  cn%norm=.true.;call cn%fit(x,y,[2._dp,-1._dp,1._dp,-1._dp])
  call require(all(ieee_is_nan(cn%feature_log_prob_(1,:))),'undefined Complement normalization poisons entire row')
  print *,'Signed discrete NB counts, IEEE probabilities and weighted scores: PASS'
end program
