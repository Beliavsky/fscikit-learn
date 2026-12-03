program test_sparse_affinity
  use sklearn_cluster,only:affinity_propagation
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_common,only:dp,require
  use,intrinsic::ieee_arithmetic,only:ieee_value,ieee_quiet_nan
  use,intrinsic::ieee_exceptions,only:ieee_all,ieee_underflow,ieee_get_flag,ieee_set_flag,ieee_get_halting_mode
  implicit none
  type(affinity_propagation)::model,dense,copy
  type(csr_matrix)::x,q,saved
  real(dp)::a(6,2),wide(6,6),sim(6,6)
  integer,allocatable::labels(:)
  integer::i
  logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
  character(40)::mode
  call get_command_argument(1,mode)
  if(mode=='memory')then
    call memory_case();stop
  end if
  a(:,1)=[-3._dp,-2._dp,-1._dp,1._dp,2._dp,3._dp];a(:,2)=0
  x=csr_from_dense(a);q=x;saved=x;model%preference=-5
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');labels=model%predict(x)
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('precomputed_sparse');model%affinity='precomputed';call model%fit(x)
    case('query_width');call model%fit(x);q%n_cols=3;labels=model%predict(q)
    case('query_nonfinite');call model%fit(x);q%data(1)=ieee_value(0._dp,ieee_quiet_nan);labels=model%predict(q)
    case('damping');model%damping=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x)
    case('preferences');allocate(model%preference_values(0));call model%fit(x)
    case('stale_width')
      call model%fit(a);model%affinity='precomputed';sim=-1
      do i=1,6;sim(i,i)=0;end do
      call model%fit(sim);wide=0;labels=model%predict(wide)
    case default;error stop 'unknown sparse affinity guard'
    end select
    error stop 'sparse affinity guard accepted input'
  end if
  call ieee_set_flag(ieee_all,.false.);call ieee_set_flag(ieee_underflow,.true.)
  call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
  labels=model%fit_predict(x)
  call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
  call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'CSR affinity preserves caller IEEE state')
  call require(all(labels==[0,0,0,1,1,1]),'CSR affinity propagated labels')
  call require(allocated(model%cluster_centers_csr_).and..not.allocated(model%cluster_centers_), &
    'CSR affinity owns sparse exemplar storage')
  call require(all(model%cluster_centers_csr_%data==[-2._dp,2._dp]),'CSR affinity exemplar features')
  dense=model;call dense%fit(a)
  call require(all(dense%labels_==labels).and.all(model%predict(a)==labels),'mixed affinity feature prediction')
  call require(all(dense%predict(x)==labels),'CSR queries after dense affinity fit')
  copy=model;x%data=999
  call require(all(copy%cluster_centers_csr_%data==[-2._dp,2._dp]),'CSR affinity centers own their features')
  x=saved
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'CSR affinity caller storage')
  wide=0;wide(:,1)=a(:,1);q=csr_from_dense(wide);call model%fit(q)
  labels=model%predict(q);model%affinity='precomputed';sim=-1
  do i=1,6;sim(i,i)=0;end do
  call model%fit(sim)
  call require(all(model%predict(q)==labels).and.any(model%labels_/=labels), &
    'Source feature centers survive precomputed refits')
  model%affinity='euclidean';call model%fit(a)
  call require(allocated(model%cluster_centers_).and..not.allocated(model%cluster_centers_csr_), &
    'dense affinity refit resets center storage kind')
  model%max_iter=1;model%preference=-1.e9_dp;call model%fit(x)
  call require(model%cluster_centers_csr_%n_rows==0.and.all(model%predict(x)==-1),'CSR no-exemplar predictions')
  call model%fit(a);model%affinity='precomputed';sim=-1
  do i=1,6;sim(i,i)=0;end do
  call model%fit(sim);wide=0
  call require(all(model%predict(wide)==-1),'retained empty dense centers permit changed precomputed width')
  print *,'CSR affinity exemplars, mixed predictions, refits, ownership and IEEE state passed'
contains
  subroutine memory_case()
    integer,parameter::n=128,p=1000000
    type(affinity_propagation)::large
    type(csr_matrix)::features
    integer::j
    features%n_rows=n;features%n_cols=p;features%indptr=[(j,j=1,n+1)]
    features%indices=spread(1,1,n);features%data=spread(1._dp,1,n)
    large%preference=1;call large%fit(features)
    call require(large%n_features_in_==p.and.large%cluster_centers_csr_%n_rows==n,'wide CSR affinity centers')
    call require(all(large%predict(features)==0),'wide CSR affinity prediction')
    print *,'128 x 1000000 CSR affinity passed without dense features or exemplar tables'
  end subroutine
end program
