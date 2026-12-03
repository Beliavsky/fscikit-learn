program test_sparse_lof
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense,csr_from_arrays
  use sklearn_outlier,only:local_outlier_factor
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  implicit none
  type(local_outlier_factor)::model,dense
  type(csr_matrix)::x,q,saved
  real(dp)::a(6,2),b(2,2),wide(6,3)
  real(dp),allocatable::score(:),original(:),factors(:)
  integer,allocatable::labels(:)
  character(40)::mode
  call get_command_argument(1,mode)
  a(:,1)=[0._dp,.1_dp,.2_dp,.3_dp,.4_dp,10._dp];a(:,2)=2*a(:,1)
  b(1,:)=a(1,:);b(2,:)=20
  x=csr_from_dense(a);q=csr_from_dense(b);saved=x
  model%n_neighbors=2;model%algorithm='brute'
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');score=model%score_samples(q)
    case('one_sample');call model%fit(a(:1,:))
    case('neighbors');model%n_neighbors=0;call model%fit(x)
    case('contamination');model%contamination=.6_dp;call model%fit(x)
    case('nan_contamination');model%contamination=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('metric');model%metric='bad';call model%fit(x)
    case('sparse_power');model%p=3;call model%fit(x)
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('precomputed_shape');model%metric='precomputed';call model%fit(x)
    case('precomputed_negative')
      x=csr_from_dense(-spread(a(:,1),2,6),store_zeros=.true.)
      model%metric='precomputed';call model%fit(x)
    case('novelty');call model%fit(x);score=model%score_samples(q)
    case('fit_predict_novelty');model%novelty=.true.;labels=model%fit_predict(x)
    case('query_width');model%novelty=.true.;call model%fit(x);q%n_cols=3;score=model%score_samples(q)
    case('query_nonfinite')
      model%novelty=.true.;call model%fit(x)
      q%data(1)=ieee_value(0._dp,ieee_quiet_nan);score=model%score_samples(q)
    case('tree_sparse_query')
      model%novelty=.true.;model%algorithm='kd_tree';call model%fit(a);score=model%score_samples(q)
    case('precomputed_edges')
      x=csr_from_arrays(6,6,[1,2,3,4,5,6,7],[1,2,3,4,5,6],spread(0._dp,1,6))
      model%metric='precomputed';call model%fit(x)
    case default;error stop 'unknown LOF guard'
    end select
    error stop 'LOF guard unexpectedly accepted input'
  end if
  labels=model%fit_predict(x)
  call require(all(labels(:5)==1).and.labels(6)==-1,'CSR LOF isolated outlier')
  call require(model%n_features_in_==2.and.model%n_samples_fit_==6,'CSR LOF fitted metadata')
  call require(.not.allocated(model%x_),'CSR LOF must not allocate dense training storage')
  factors=model%negative_outlier_factor_
  model%novelty=.true.;call model%fit(x);score=model%score_samples(q)
  dense%n_neighbors=2;dense%algorithm='brute';dense%novelty=.true.;call dense%fit(a)
  call require(maxval(abs(score-dense%score_samples(b)))<1.e-9_dp,'mixed dense/CSR LOF queries')
  call require(maxval(abs(model%score_samples(b)-score))<1.e-9_dp,'dense queries after CSR fit')
  call require(maxval(abs(dense%score_samples(q)-score))<1.e-9_dp,'CSR queries after dense fit')
  labels=model%predict()
  call require(all(labels(:5)==1).and.labels(6)==-1,'LOF omitted novelty query uses training scores')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'LOF preserves caller CSR storage')
  original=score;x%data=1000
  call require(maxval(abs(model%score_samples(q)-original))==0,'LOF owns fitted CSR data')
  model%metric='manhattan';model%p=1;model%n_neighbors=5
  call require(maxval(abs(model%score_samples(q)-original))==0,'LOF query uses fitted controls')
  wide(:,:2)=a;wide(:,3)=a(:,1)**2
  call model%fit(wide)
  call require(allocated(model%x_).and.model%n_features_in_==3,'CSR to dense LOF refit')
  x=saved;call model%fit(x)
  call require(.not.allocated(model%x_).and.model%n_features_in_==2,'dense to CSR LOF refit')
  a=0;x=csr_from_dense(a);model%n_neighbors=20;model%contamination=.5_dp
  model%metric='cosine';call model%fit(x)
  call require(model%n_neighbors_==5,'CSR LOF clamps neighbors')
  call require(all(model%negative_outlier_factor_==-1),'empty CSR LOF duplicate scores')
  call require(model%offset_==-1,'CSR LOF percentile threshold')
  call raw_duplicate_threshold_regression()
  print *, 'CSR LOF ownership, mixed queries, fitted controls, metadata and refits passed'
contains
  subroutine raw_duplicate_threshold_regression()
    type(local_outlier_factor)::detector
    type(csr_matrix)::raw
    integer::i
    integer,allocatable::labels(:)
    real(dp),parameter::values(63)=[ &
      -0.29999999999999999_dp, -0.89999999999999991_dp, 0.074999999999999997_dp, &
      0.22499999999999998_dp, 0.34999999999999998_dp, 1.0499999999999998_dp, &
      0._dp, -0.050000000000000003_dp, -0.15000000000000002_dp, &
      -0.074999999999999997_dp, -0.22499999999999998_dp, -0.050000000000000003_dp, &
      -0.15000000000000002_dp, 0._dp, -0.29999999999999999_dp, &
      -0.89999999999999991_dp, 0.074999999999999997_dp, 0.22499999999999998_dp, &
      0.34999999999999998_dp, 1.0499999999999998_dp, 0._dp, &
      0.22500000000000001_dp, 0.67500000000000004_dp, -0.050000000000000003_dp, &
      -0.15000000000000002_dp, -0.27500000000000002_dp, -0.82500000000000007_dp, &
      0._dp, 0.45000000000000001_dp, 1.3500000000000001_dp, &
      -0.17499999999999999_dp, -0.52499999999999991_dp, 0.17499999999999999_dp, &
      0.52499999999999991_dp, 0._dp, 0._dp, &
      0._dp, -0.25_dp, -0.75_dp, &
      0.10000000000000001_dp, 0.30000000000000004_dp, 0._dp, &
      -0.32500000000000001_dp, -0.97500000000000009_dp, 0.10000000000000001_dp, &
      0.30000000000000004_dp, -0.20000000000000001_dp, -0.60000000000000009_dp, &
      0._dp, 0.27500000000000002_dp, 0.82500000000000007_dp, &
      -0.45000000000000001_dp, -1.3500000000000001_dp, 0.125_dp, &
      0.375_dp, 0._dp, -0.17499999999999999_dp, &
      -0.52499999999999991_dp, 0.34999999999999998_dp, 1.0499999999999998_dp, &
      0.074999999999999997_dp, 0.22499999999999998_dp, 0._dp ]
    ! sklearn 1.6.1: stored-entry products must precede duplicate coalescing.
    raw=csr_from_arrays(9,3,[(1+7*i,i=0,9)], &
      reshape(spread([3,3,2,2,1,1,1],2,9),[63]),values)
    detector%algorithm='brute';detector%n_neighbors=8;detector%contamination=.5_dp
    detector%metric='euclidean'
    labels=detector%fit_predict(raw)
    call require(all(labels==[1,-1,1,1,1,-1,1,1,1]),'raw duplicate LOF percentile labels')
  end subroutine
end program
