program test_sparse_lof
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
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
      a=0;x=csr_from_dense(spread(a(:,1),2,6));model%metric='precomputed';call model%fit(x)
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
  print *, 'CSR LOF ownership, mixed queries, fitted controls, metadata and refits passed'
end program
