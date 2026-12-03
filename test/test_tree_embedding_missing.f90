program test_tree_embedding_missing
  use sklearn_tree_embedding, only: random_trees_embedding
  use sklearn_sparse, only: csr_matrix
  use sklearn_common, only: dp,require
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  implicit none
  type(random_trees_embedding) :: model,fresh
  type(csr_matrix) :: encoded,path
  real(dp) :: x(24,3),w(24),nan
  real(dp), allocatable :: dense(:,:)
  integer, allocatable :: indicator(:,:),leaves(:,:)
  integer :: i
  nan=ieee_value(0._dp,ieee_quiet_nan)
  do i=1,24
    x(i,:)=[sin(real(i,dp)),real(mod(i,5),dp),cos(real(i,dp))]
  end do
  x(1,:)=nan; x(::3,2)=nan; w=1; w(::5)=0
  model%n_estimators=3; model%random_state=42; model%max_depth=4
  encoded=model%fit_transform_csr(x,w); dense=model%transform(x)
  call require(all(encoded%to_dense()==dense),'missing embedding CSR/dense equality')
  call require(all(sum(dense,dim=2)==3),'missing rows have one code per tree')
  path=model%decision_path_csr(x); indicator=model%decision_path(x)
  call require(all(path%to_dense()==real(indicator,dp)),'missing embedding path storage parity')
  model%warm_start=.true.; model%n_estimators=5; call model%fit(x,w)
  fresh%n_estimators=5; fresh%random_state=42; fresh%max_depth=4; call fresh%fit(x,w)
  leaves=model%apply(x)
  call require(all(leaves==fresh%apply(x)),'missing warm leaves equal one-shot leaves')
  call require(all(model%estimator_seeds_==fresh%estimator_seeds_),'missing warm seed stream')
  model%one_hot_encoder_%drop='first'; call model%fit(x(:8,:),w(:8))
  encoded=model%transform_csr(x(:8,:))
  call require(model%n_added_==0.and.encoded%nnz()==8*5,'missing no-growth encoder rebuild')
  call require(model%one_hot_encoder_%drop=='none','missing no-growth encoder defaults')
  x=nan; model%warm_start=.false.; encoded=model%fit_transform_csr(x)
  call require(encoded%n_cols==5.and.encoded%nnz()==24*5,'all-missing root-only encoding')
  call require(all(model%feature_importances_==0),'all-missing feature importance identity')
  print *, 'Missing RandomTreesEmbedding: PASS'
end program
