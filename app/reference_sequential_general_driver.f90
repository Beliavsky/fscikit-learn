program reference_sequential_general_driver
  use sklearn_common,only:dp
  use sklearn_sequential_selection,only:sequential_feature_selector
  use sklearn_linear_model,only:linear_regression,ridge,logistic_regression
  use sklearn_naive_bayes,only:gaussian_nb
  use sklearn_neighbors,only:kneighbors_classifier,kneighbors_regressor
  use sklearn_dummy,only:dummy_regressor
  use sklearn_tree,only:decision_tree_classifier,decision_tree_regressor
  use sklearn_sparse,only:csr_matrix,csr_from_dense
  use sklearn_csc,only:csc_matrix,csc_from_csr
  use sklearn_base_dispatch,only:labels,regression
  use sklearn_sparse_leaf_dispatch,only:sparse_labels,sparse_regression
  use sklearn_fold_splitters,only:kfold
  use sklearn_metrics,only:accuracy_score,mean_absolute_error
  use sklearn_feature_extraction,only:feature_string
  implicit none
  type(sequential_feature_selector)::model
  type(linear_regression)::ols
  type(ridge)::reg
  type(logistic_regression)::lr
  type(gaussian_nb)::nb
  type(kneighbors_classifier)::knn
  type(kneighbors_regressor)::knr
  type(dummy_regressor)::dummy
  type(decision_tree_classifier)::tree
  type(decision_tree_regressor)::rtree
  type(csr_matrix)::a,q,s
  type(csc_matrix)::c,cq,inverse
  type(kfold)::kf
  type(feature_string),allocatable::names(:)
  class(*),allocatable::estimator
  real(dp),allocatable::x(:,:),query(:,:),yr(:),z(:,:),restored(:,:)
  integer,allocatable::yi(:)
  integer::n,p,m,base,storage,backward,fractional,use_tol,fold_mode,callback,unit,out,i
  character(1024)::input,output
  call get_command_argument(1,input);call get_command_argument(2,output)
  open(newunit=unit,file=trim(input),status='old')
  read(unit,*)n,p,m,base,storage,backward,model%cv,model%n_features_to_select,fractional,model%feature_fraction, &
    use_tol,model%tol,fold_mode,callback
  read(unit,'(a)')model%scoring
  allocate(x(n,p),query(m,p),yr(n),yi(n));read(unit,*)yr
  yi=nint(yr)
  do i=1,n;read(unit,*)x(i,:);enddo
  do i=1,m;read(unit,*)query(i,:);enddo
  close(unit)
  model%use_fraction=fractional/=0;model%use_tol=use_tol/=0
  if(backward/=0)model%direction='backward'
  if(fold_mode==1)then
    kf%n_splits=3;model%cv_splits=kf%split(n)
  endif
  if(callback/=0)model%score_function=>custom_score
  reg%alpha=.7_dp;reg%solver='svd'
  lr%solver='lbfgs';lr%c=.8_dp;lr%tol=1.e-10_dp;lr%max_iter=500
  knn%n_neighbors=3;knr%n_neighbors=3
  tree%max_depth=3;tree%random_state=7;rtree%max_depth=3;rtree%random_state=7
  select case(base)
  case(0);allocate(estimator,source=ols)
  case(1);allocate(estimator,source=reg)
  case(2);allocate(estimator,source=knr)
  case(3);allocate(estimator,source=lr)
  case(4);allocate(estimator,source=nb)
  case(5);allocate(estimator,source=knn)
  case(6);allocate(estimator,source=dummy)
  case(7);allocate(estimator,source=tree)
  case(8);allocate(estimator,source=rtree)
  end select
  a=csr_from_dense(x);q=csr_from_dense(query);c=csc_from_csr(a);cq=csc_from_csr(q)
  select case(storage)
  case(0)
    if(any(base==[3,4,5,7]))then
      call model%fit(x,yi,estimator)
    else
      call model%fit(x,yr,estimator)
    endif
    z=model%transform(query)
    if(size(z,2)>0)restored=model%inverse_transform(z)
  case(1,2)
    if(any(base==[3,4,5,7]))then
      if(storage==1)then
        call model%fit(a,yi,estimator)
      else
        call model%fit(c,yi,estimator)
      endif
    else
      if(storage==1)then
        call model%fit(a,yr,estimator)
      else
        call model%fit(c,yr,estimator)
      endif
    endif
    if(storage==1)then
      s=model%transform(q)
    else
      s=model%transform(cq)
    endif
    z=s%to_dense()
    if(size(z,2)>0)then
      inverse=model%inverse_transform(s);restored=inverse%to_dense()
    endif
  end select
  open(newunit=out,file=trim(output),status='replace')
  write(out,*)model%n_features_in_,model%n_features_to_select_
  write(out,*)merge(1,0,model%support_)
  write(out,*)model%get_support_indices()
  names=model%get_feature_names_out()
  do i=1,size(names);write(out,'(a)')names(i)%text;enddo
  do i=1,m;write(out,'(*(es25.16e3,1x))')z(i,:);enddo
  if(allocated(restored))then
    do i=1,m;write(out,'(*(es25.16e3,1x))')restored(i,:);enddo
  endif
  close(out)
contains
  real(dp)function custom_score(model,x,stored,yr,yi)result(value)
    class(*),intent(in)::model
    real(dp),optional,intent(in)::x(:,:),yr(:)
    type(csr_matrix),optional,intent(in)::stored
    integer,optional,intent(in)::yi(:)
    if(present(yr))then
      if(present(stored))then
        value=-mean_absolute_error(yr,sparse_regression(model,stored))
      else
        value=-mean_absolute_error(yr,regression(model,x))
      endif
    else
      if(present(stored))then
        value=accuracy_score(yi,sparse_labels(model,stored))
      else
        value=accuracy_score(yi,labels(model,x))
      endif
    endif
  end function
end program
