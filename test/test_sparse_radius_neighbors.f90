program test_sparse_radius_neighbors
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_neighbors,only:radius_neighbors_regressor,radius_neighbors_classifier,neighbor_probability,radius_neighbors_graph
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions
  implicit none
  type(radius_neighbors_regressor)::reg,saved
  type(radius_neighbors_classifier)::clf
  type(csr_matrix)::x,q,graph,precomputed
  type(neighbor_probability),allocatable::prob(:)
  real(dp)::a(4,2),b(4,2),targets(4,2),wanted(3,2),dist(4,4)
  real(dp),allocatable::pred(:,:),values(:,:)
  integer::cy(4,2),expected(4,2),i,j
  integer,allocatable::labels(:,:),vector(:)
  logical::before(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),new_modes(size(ieee_all))
  character(40)::case_name
  reg%algorithm='brute';clf%algorithm='brute'
  if(command_argument_count()>0)then
    call get_command_argument(1,case_name);call invalid_input()
  end if
  a(:,1)=[0._dp,1._dp,2._dp,4._dp];a(:,2)=0
  b(:,1)=[0._dp,.5_dp,3._dp,20._dp];b(:,2)=0
  targets(:,1)=10*a(:,1);targets(:,2)=4-a(:,1)
  wanted(:,1)=[0._dp,5._dp,30._dp];wanted(:,2)=[4._dp,3.5_dp,1._dp]
  cy(:,1)=[0,0,1,1];cy(:,2)=[-7,4,4,11]
  expected(:,1)=[0,0,1,0];expected(:,2)=[-7,-7,4,4]
  x=csr_from_dense(a);q=csr_from_dense(b)
  reg%weights='distance';reg%radius=1;call reg%fit(x,targets)
  call ieee_get_flag(ieee_all,before);call ieee_get_halting_mode(ieee_all,modes)
  pred=reg%predict_matrix(q)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,new_modes)
  call require(all(before.eqv.after).and.all(modes.eqv.new_modes),'CSR radius prediction preserves IEEE state')
  call require(maxval(abs(pred(:3,:)-wanted))<1.e-13_dp,'analytic CSR radius joint regression')
  call require(all(ieee_is_nan(pred(4,:))),'empty CSR radius regression is NaN')
  pred=reg%predict_matrix(b(:3,:))
  call require(maxval(abs(pred-wanted))<1.e-13_dp,'dense query after CSR radius fit')
  saved=reg;reg%radius=0;pred=reg%predict_matrix()
  call require(all(ieee_is_nan(pred)),'omitted CSR radius query excludes self')
  pred=reg%predict_matrix(x)
  call require(all(pred==targets),'explicit CSR radius query retains self')
  reg=saved;q=csr_from_dense(b(:3,:))
  call require(abs(reg%score(q,wanted)-1)<1.e-14_dp,'CSR radius joint regression score')
  graph=radius_neighbors_graph(reg,1._dp,mode='distance')
  call require(size(graph%data)==4.and.all(graph%data==1),'functional radius graph after CSR fit')
  call reg%fit(a,targets);pred=reg%predict_matrix(q)
  call require(maxval(abs(pred-wanted))<1.e-13_dp,'CSR radius query after dense refit')
  q=csr_from_dense(b);clf%weights='distance';clf%radius=1;clf%outlier_mode='most_frequent'
  call clf%fit(x,cy);labels=clf%predict_matrix(q)
  call require(all(labels==expected),'CSR radius joint class labels and frequent outliers')
  prob=clf%predict_proba_multioutput(q)
  call require(all(prob(2)%classes==[-7,4,11]),'CSR radius ragged class metadata')
  call require(all(prob(2)%values(2,:)==[.5_dp,.5_dp,0._dp]),'CSR radius distance probabilities')
  call require(all(prob(2)%values(4,:)==[0._dp,1._dp,0._dp]),'CSR radius frequent outlier probability')
  clf%outlier_mode='label';clf%outlier_label=-99;call clf%fit(x,cy(:,1))
  vector=clf%predict(q);call require(all(vector==[0,0,1,-99]),'CSR radius unknown outlier label')
  values=clf%predict_proba(q);call require(all(values(4,:)==0),'unknown outlier has zero probabilities')
  call clf%fit(a,cy(:,1));vector=clf%predict(q)
  call require(all(vector==[0,0,1,-99]),'CSR radius query after dense classification refit')
  clf%metric='manhattan';clf%weights='uniform';clf%outlier_mode='most_frequent'
  call clf%fit(x,cy(:,1));values=clf%predict_proba(q)
  call require(all(values(4,:)==0),'Source uniform ClassMode literal most_frequent outlier probabilities')
  clf%weights='distance';values=clf%predict_proba(q)
  call require(all(values(4,:)==[1._dp,0._dp]),'distance fallback uses fitted most_frequent outlier label')
  do i=1,4
    do j=1,4
      dist(i,j)=abs(a(i,1)-a(j,1))
    end do
  end do
  precomputed=csr_from_dense(dist,store_zeros=.true.)
  reg%metric='precomputed';reg%radius=0;call reg%fit(precomputed,targets)
  q=csr_from_dense(dist(:1,:),store_zeros=.true.);pred=reg%predict_matrix(q)
  call require(all(pred(1,:)==targets(1,:)),'CSR precomputed stored-zero radius regression')
  call require(all(x%to_dense()==a),'CSR radius preserves caller features')
  precomputed=csr_from_arrays(2,1,[1,3,5],[1,1,1,1],[.25_dp,.75_dp,.5_dp,1.5_dp])
  reg%metric='l2';reg%radius=0;call reg%fit(precomputed,[1._dp,2._dp])
  graph=radius_neighbors_graph(reg,0._dp,mode='distance',metric='l2',p=2._dp)
  call require(size(graph%data)==0,'functional CSR l2 graph uses generic metric for raw duplicates')
  graph=radius_neighbors_graph(reg,0._dp,metric='l2',p=2._dp,include_self=.true.)
  call require(size(graph%data)==2.and.all(graph%indices==[1,2]),'functional CSR l2 diagonal inclusion')
  reg%metric='cosine';call reg%fit(x,targets)
  graph=radius_neighbors_graph(reg,0._dp,metric='cosine',include_self=.true.)
  do i=1,graph%n_rows
    call require(any(graph%indices(graph%indptr(i):graph%indptr(i+1)-1)==i), &
      'cosine functional CSR identity graph includes exact-zero diagonal')
  end do
  print *,'CSR radius regression, classification, outliers and refits: PASS'
contains
  subroutine invalid_input()
    type(csr_matrix)::sx,query
    type(radius_neighbors_regressor)::rr
    type(radius_neighbors_classifier)::cc
    real(dp)::dense(2,2)
    real(dp),allocatable::result(:)
    integer,allocatable::class_result(:)
    dense=0;dense(1,1)=1;dense(2,2)=1
    sx=csr_from_dense(dense);query=csr_from_dense(reshape([30._dp,30._dp],[1,2]))
    if(index(trim(case_name),'query_')==1)call rr%fit(sx,[1._dp,2._dp])
    select case(trim(case_name))
    case('unfitted')
      result=rr%predict(query)
    case('fit_regression_targets')
      call rr%fit(sx,[1._dp])
    case('fit_classification_targets')
      call cc%fit(sx,[0])
    case('fit_nan')
      sx%data(1)=ieee_value(0._dp,ieee_quiet_nan);call rr%fit(sx,[1._dp,2._dp])
    case('fit_structure')
      sx%indptr(3)=sx%indptr(3)+1;call rr%fit(sx,[1._dp,2._dp])
    case('fit_weights')
      rr%weights='invalid';call rr%fit(sx,[1._dp,2._dp])
    case('fit_radius')
      rr%radius=-1;call rr%fit(sx,[1._dp,2._dp])
    case('fit_precomputed_shape')
      rr%metric='precomputed';sx%n_cols=3;call rr%fit(sx,[1._dp,2._dp])
    case('fit_metric')
      rr%p=3;call rr%fit(sx,[1._dp,2._dp])
    case('query_features')
      query=csr_from_dense(reshape([1._dp,2._dp,3._dp],[1,3]));result=rr%predict(query)
    case('query_nan')
      query%data(1)=ieee_value(0._dp,ieee_quiet_nan);result=rr%predict(query)
    case('query_empty')
      query=csr_from_arrays(0,2,[1],[integer::],[real(dp)::]);result=rr%predict(query)
    case('class_empty')
      cc%radius=.1_dp;cc%outlier_mode='error';call cc%fit(sx,[0,1]);class_result=cc%predict(query)
    case('outlier_label_shape')
      cc%outlier_mode='label';cc%outlier_labels=[-99,99];call cc%fit(sx,[0,1])
    end select
    call require(.false.,'unknown or accepted CSR radius invalid-input case')
  end subroutine
end program
