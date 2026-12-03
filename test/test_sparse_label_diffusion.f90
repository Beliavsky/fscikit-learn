program test_sparse_label_diffusion
  use sklearn_common,only:dp,require
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_semi_supervised,only:label_propagation,label_spreading
  use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan
  implicit none
  type(label_propagation)::model,dense
  type(label_spreading)::spreading
  type(csr_matrix)::x,q,saved
  real(dp)::a(6,2),b(2,2),wide(6,3)
  real(dp),allocatable::prob(:,:),original(:,:)
  integer::y(6)
  integer,allocatable::prediction(:)
  character(40)::mode
  call get_command_argument(1,mode)
  a(:,1)=[0._dp,1._dp,2._dp,10._dp,11._dp,12._dp];a(:,2)=0
  y=[-7,-1,-1,11,-1,-1];b=a([2,4],:)
  x=csr_from_dense(a);q=csr_from_dense(b);saved=x
  if(len_trim(mode)>0)then
    select case(trim(mode))
    case('unfitted');prob=model%predict_proba(q)
    case('neighbors');model%n_neighbors=0;call model%fit(x,y)
    case('kernel');model%kernel='bad';call model%fit(x,y)
    case('gamma');model%gamma=-1;call model%fit(x,y)
    case('tol');model%tol=-1;call model%fit(x,y)
    case('iterations');model%max_iter=0;call model%fit(x,y)
    case('labels');y=-1;call model%fit(x,y)
    case('nonfinite');x%data(1)=ieee_value(0._dp,ieee_quiet_nan);call model%fit(x,y)
    case('alpha');spreading%alpha=1;call spreading%fit(x,y)
    case('query_width');call model%fit(x,y);q%n_cols=3;prob=model%predict_proba(q)
    case('query_nonfinite')
      call model%fit(x,y);q%data(1)=ieee_value(0._dp,ieee_quiet_nan);prob=model%predict_proba(q)
    case default;error stop 'unknown label diffusion guard'
    end select
    error stop 'label diffusion guard unexpectedly accepted input'
  end if
  model%gamma=.4_dp;model%tol=1.e-10_dp;call model%fit(x,y)
  dense%gamma=model%gamma;dense%tol=model%tol;call dense%fit(a,y)
  call require(model%n_features_in_==2.and..not.allocated(model%x_),'CSR diffusion fitted storage and metadata')
  call require(maxval(abs(model%label_distributions_-dense%label_distributions_))<1.e-10_dp,'CSR RBF diffusion fit')
  original=model%predict_proba(q)
  call require(maxval(abs(original-dense%predict_proba(b)))<1.e-10_dp,'mixed diffusion probability queries')
  call require(maxval(abs(original-model%predict_proba(b)))<1.e-10_dp,'dense query after CSR diffusion fit')
  call require(all(model%predict(q)==[-7,11]),'CSR diffusion class predictions')
  call require(model%score(q,[-7,11],[1._dp,2._dp])==1,'weighted CSR diffusion score')
  call require(all(x%data==saved%data).and.all(x%indices==saved%indices).and. &
    all(x%indptr==saved%indptr),'diffusion preserves caller CSR data')
  x%data=1000
  call require(maxval(abs(model%predict_proba(q)-original))==0,'diffusion owns fitted CSR features')
  x=saved;model%kernel='knn';model%n_neighbors=1;call model%fit(x,y)
  prob=model%predict_proba(q)
  call require(all(ieee_is_nan(prob(1,:))),'disconnected KNN query returns NaN probabilities')
  call require(all(abs(prob(2,:)-[0._dp,1._dp])<1.e-15_dp),'connected KNN query probabilities')
  call require(all(model%predict(q)==[-7,11]),'NaN query argmax follows Source first class')
  model%n_neighbors=5
  call require(all(model%predict(q)==[-7,11]),'KNN diffusion retains fitted neighbor count')
  model%tol=0;model%max_iter=3;model%n_neighbors=1;call model%fit(x,y)
  call require(model%n_iter_==3.and..not.model%converged_,'zero tolerance runs full diffusion iteration budget')
  wide(:,:2)=a;wide(:,3)=a(:,1)**2;model%kernel='rbf';call model%fit(wide,y)
  call require(allocated(model%x_).and.model%n_features_in_==3,'CSR to dense diffusion refit')
  call model%fit(x,y)
  call require(.not.allocated(model%x_).and.model%n_features_in_==2,'dense to CSR diffusion refit')
  spreading%gamma=0;spreading%alpha=.8_dp;spreading%tol=1.e-10_dp;spreading%max_iter=150
  call spreading%fit(x,y)
  call require(all(spreading%transduction_==[-7,11,11,11,-7,-7]),'symmetric RBF diffusion reduction order')
  spreading%kernel='knn';spreading%n_neighbors=6;call spreading%fit(x,y)
  call require(maxval(abs(sum(spreading%label_distributions_,dim=2)-1))<1.e-12_dp,'CSR Laplacian normalization')
  print *, 'CSR diffusion ownership, NaNs, weighted scores, refits and exact symmetric labels passed'
end program
