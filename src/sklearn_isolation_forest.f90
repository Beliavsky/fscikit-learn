! IsolationForest: sklearn 1.6.1 ensemble/_iforest.py, _bagging.py and dense random tree contracts.
! BSD notices retained in LICENSES and THIRD_PARTY_NOTICES.md; native Fortran implementation.
module sklearn_isolation_forest
  use sklearn_bagging_sampling, only: sample_indices
  use sklearn_common, only: dp,require,argsort
  use sklearn_sparse,only:csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc,csr_active_prefix
  use,intrinsic::iso_fortran_env,only:int64
  use sklearn_libsvm_sparse,only:svm_sorted
  use sklearn_tree, only: decision_tree_regressor,fit_isolation_tree
  use sklearn_legacy_rng, only: legacy_random_state
  use iso_fortran_env, only: real32
  use ieee_arithmetic, only: ieee_is_finite,ieee_is_nan
  use,intrinsic::ieee_exceptions,only:ieee_status_type,ieee_get_status,ieee_set_status,ieee_set_halting_mode,ieee_all
  implicit none
  private
  public :: isolation_forest
  type :: sampled_indices
    integer, allocatable :: values(:)
  end type
  type :: isolation_forest
    integer :: n_estimators=100,max_samples=0,max_features=0,random_state=0
    integer :: n_estimators_=0,n_features_in_=0,max_samples_=0,max_features_=0
    real(dp) :: max_samples_fraction=0,max_features_fraction=0,contamination=-1,offset_=-.5_dp
    logical :: bootstrap=.false.,warm_start=.false.
    type(decision_tree_regressor), allocatable :: estimators_(:)
    type(sampled_indices), allocatable :: estimators_features_(:),estimators_samples_(:)
  contains
    procedure,private::fit_dense=>fit,fit_csr,fit_csc
    generic::fit=>fit_dense,fit_csr,fit_csc
    procedure :: score_samples_dense=>score_samples,score_samples_csr
    procedure::score_samples_csc
    generic :: score_samples=>score_samples_dense,score_samples_csr,score_samples_csc
    procedure :: decision_dense=>decision_function,decision_csr
    procedure::decision_csc
    generic :: decision_function=>decision_dense,decision_csr,decision_csc
    procedure :: predict_dense=>predict,predict_csr
    procedure::predict_csc
    generic :: predict=>predict_dense,predict_csr,predict_csc
    procedure,private::fit_predict_dense=>fit_predict,fit_predict_csr,fit_predict_csc
    generic::fit_predict=>fit_predict_dense,fit_predict_csr,fit_predict_csc
  end type
contains
  function float_features(x) result(z)
    real(dp), intent(in) :: x(:,:)
    real(dp) :: z(size(x,1),size(x,2))
    type(ieee_status_type)::status
    call require(size(x,1)>0.and.size(x,2)>0,'IsolationForest features must be nonempty')
    ! Source validate_data(dtype=float32, ensure_all_finite=False) accepts
    ! NaNs/infinities and finite values overflowing during dtype conversion.
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    z=real(real(x,real32),dp)
    call ieee_set_status(status)
  end function
  subroutine fit(self,x,sample_weight,random_state)
    class(isolation_forest),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    call fit_body(self,x,sample_weight,random_state)
  end subroutine
  subroutine fit_csr(self,x,sample_weight,random_state)
    class(isolation_forest),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    call self%fit(csc_from_csr(x),sample_weight,random_state)
  end subroutine
  subroutine fit_csc(self,x,sample_weight,random_state)
    class(isolation_forest),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp),allocatable::dummy(:,:)
    allocate(dummy(0,x%n_cols));call fit_body(self,dummy,sample_weight,random_state,sparse_input=x)
  end subroutine
  subroutine fit_body(self,x,sample_weight,random_state,sparse_input)
    class(isolation_forest), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(csc_matrix),optional,intent(in)::sparse_input
    type(csc_matrix)::design,selected
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(legacy_random_state),target::local_target_rng,local_seed_rng
    type(legacy_random_state),pointer::target_rng,seed_rng
    type(legacy_random_state)::bag_rng,tree_rng
    type(decision_tree_regressor), allocatable :: trees(:)
    type(sampled_indices), allocatable :: features(:),samples(:)
    real(dp),allocatable::z(:,:),y(:),w(:),tree_weights(:)
    real(dp), allocatable :: scores(:)
    integer, allocatable :: order(:),forest_seeds(:)
    real(dp) :: position
    integer :: n,p,m,nf,old,i,k,seed,tree_seed,depth,lo,hi
    if(present(sparse_input))then
      design=float_csc(sparse_input);n=design%n_rows;p=design%n_cols
      allocate(z(0,p))
    else
      z=float_features(x);n=size(x,1);p=size(x,2)
    end if
    allocate(y(n),w(n),tree_weights(n))
    call require(self%n_estimators>0,'invalid IsolationForest estimator count or seed')
    if(.not.present(random_state))call require(self%random_state>=0,'invalid IsolationForest estimator count or seed')
    call require(all(ieee_is_finite([self%max_samples_fraction,self%max_features_fraction,self%contamination])), &
      'nonfinite IsolationForest controls')
    call require(self%max_samples>=0.and.self%max_features>=0,'negative IsolationForest sampling count')
    call require(self%max_samples_fraction>=0.and.self%max_samples_fraction<=1.and. &
      self%max_features_fraction>=0.and.self%max_features_fraction<=1,'invalid IsolationForest sampling fraction')
    call require(.not.(self%max_samples>0.and.self%max_samples_fraction>0).and. &
      .not.(self%max_features>0.and.self%max_features_fraction>0),'IsolationForest sampling count/fraction conflict')
    call require(self%contamination==-1.or.(self%contamination>0.and.self%contamination<=.5_dp), &
      'IsolationForest contamination must be -1 (auto) or in (0,.5]')
    if(present(random_state))then
      target_rng=>random_state;seed_rng=>random_state
    else
      call local_target_rng%seed(self%random_state);call local_seed_rng%seed(self%random_state)
      target_rng=>local_target_rng;seed_rng=>local_seed_rng
    end if
    do i=1,n
      y(i)=target_rng%uniform()
    end do
    m=min(256,n)
    if(self%max_samples>0) m=min(self%max_samples,n)
    if(self%max_samples_fraction>0) m=int(self%max_samples_fraction*n)
    call require(m>0.or.self%bootstrap,'IsolationForest sampling fraction selects no rows without bootstrap')
    nf=p
    if(self%max_features>0) nf=self%max_features
    if(self%max_features_fraction>0) nf=max(1,int(self%max_features_fraction*p))
    call require(nf<=p,'IsolationForest max_features exceeds input features')
    old=0
    if(self%warm_start.and.allocated(self%estimators_)) then
      old=size(self%estimators_)
      call require(p==self%n_features_in_,'IsolationForest warm-start feature count mismatch')
      call require(self%n_estimators>=old,'IsolationForest warm_start cannot reduce n_estimators')
    end if
    allocate(trees(self%n_estimators),features(self%n_estimators),samples(self%n_estimators))
    if(old>0) then
      trees(:old)=self%estimators_; features(:old)=self%estimators_features_; samples(:old)=self%estimators_samples_
    end if
    allocate(forest_seeds(self%n_estimators-old))
    if(self%n_estimators>old)then
      do k=1,old
        seed=seed_rng%integer_index(2147483647)-1
      end do
      do k=1,size(forest_seeds)
        forest_seeds(k)=seed_rng%integer_index(2147483647)-1
      end do
    end if
    w=1
    if(present(sample_weight).and.self%n_estimators>old)then
      call require(size(sample_weight)==n,'IsolationForest sample weight shape mismatch')
      call require(all(ieee_is_finite(sample_weight)),'IsolationForest weights must be finite')
      w=sample_weight
    end if
    depth=0
    do while(2._dp**depth<max(m,2))
      depth=depth+1
    end do
    do k=old+1,self%n_estimators
      seed=forest_seeds(k-old)
      call tree_rng%seed(seed); tree_seed=tree_rng%integer_index(2147483647)-1
      call bag_rng%seed(seed)
      features(k)%values=sample_indices(bag_rng,p,nf,.false.)
      samples(k)%values=sample_indices(bag_rng,n,m,self%bootstrap)
      tree_weights=0
      if(self%bootstrap) then
        do i=1,m
          tree_weights(samples(k)%values(i))=tree_weights(samples(k)%values(i))+1
        end do
        tree_weights=tree_weights*w
      else
        tree_weights(samples(k)%values)=w(samples(k)%values)
      end if
      call require(all(ieee_is_finite(tree_weights)),'IsolationForest bootstrap weight overflow')
      trees(k)%max_depth=depth; trees(k)%max_features=1; trees(k)%random_thresholds=.true.
      trees(k)%random_state=tree_seed
      if(present(sparse_input))then
        selected=csc_columns(design,features(k)%values)
        call fit_isolation_tree(trees(k),selected,y,tree_weights)
      else
        call fit_isolation_tree(trees(k),z(:,features(k)%values),y,tree_weights)
      end if
    end do
    call move_alloc(trees,self%estimators_); call move_alloc(features,self%estimators_features_)
    call move_alloc(samples,self%estimators_samples_)
    self%n_estimators_=self%n_estimators; self%n_features_in_=p; self%max_samples_=m; self%max_features_=nf
    self%offset_=-.5_dp
    if(self%contamination/=-1) then
      if(present(sparse_input))then
        scores=self%score_samples(csr_from_csc(design))
      else
        scores=self%score_samples(z)
      end if
      order=argsort(scores);position=1+(n-1)*self%contamination
      lo=floor(position); hi=ceiling(position)
      self%offset_=scores(order(lo))+(position-lo)*(scores(order(hi))-scores(order(lo)))
    end if
  end subroutine
  real(dp) function path_length(n) result(value)
    integer, intent(in) :: n
    value=0
    if(n==2) then
      value=1
    else if(n>2) then
      value=2*(log(real(n-1,dp))+.577215664901532860606512090082_dp)-2*real(n-1,dp)/n
    end if
  end function
  function score_samples(self,x) result(scores)
    class(isolation_forest), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: scores(size(x,1)),z(size(x,1),size(x,2)),denominator
    integer :: leaves(size(x,1)),k,i,node
    call require(allocated(self%estimators_),'IsolationForest is not fitted')
    call require(size(x,2)==self%n_features_in_,'IsolationForest query feature count mismatch')
    z=float_features(x); scores=0
    do k=1,size(self%estimators_)
      if(self%max_features_==size(z,2))then
        leaves=isolation_leaves(self%estimators_(k),z)
      else
        leaves=isolation_leaves(self%estimators_(k),z(:,self%estimators_features_(k)%values))
      end if
      do i=1,size(scores)
        node=leaves(i)
        scores(i)=scores(i)+(real(self%estimators_(k)%nodes_(node)%depth+1,dp)+ &
          path_length(self%estimators_(k)%nodes_(node)%n_samples)-1)
      end do
    end do
    denominator=size(self%estimators_)*path_length(self%max_samples_)
    if(denominator==0) then
      scores=-.5_dp
    else
      scores=-2._dp**(-scores/denominator)
    end if
  end function
  function decision_function(self,x) result(scores)
    class(isolation_forest), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp) :: scores(size(x,1))
    scores=self%score_samples(x)-self%offset_
  end function
  function predict(self,x) result(labels)
    class(isolation_forest), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer :: labels(size(x,1))
    labels=merge(1,-1,self%decision_function(x)>=0)
  end function
  function fit_predict(self,x,sample_weight,random_state) result(labels)
    class(isolation_forest), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    integer :: labels(size(x,1))
    call self%fit(x,sample_weight,random_state); labels=self%predict(x)
  end function
  function float_sparse(x)result(z)
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::z
    type(ieee_status_type)::status
    real(real32)::summed
    integer::i,e,first,last,destination,start
    call require(x%n_rows>0.and.x%n_cols>0,'IsolationForest CSR features must be nonempty')
    z=csr_active_prefix(x)
    ! Source CSR real64->float32 casts each stored value, then sorts/coalesces
    ! in float32 arithmetic. It accepts NaN/Inf and cast/duplicate overflow.
    call ieee_get_status(status);call ieee_set_halting_mode(ieee_all,.false.)
    z%data=real(real(z%data,real32),dp);z=svm_sorted(z)
    destination=1
    do i=1,x%n_rows
      first=z%indptr(i);last=z%indptr(i+1)-1;start=destination;z%indptr(i)=destination
      do e=first,last
        if(destination>start)then
          if(z%indices(destination-1)==z%indices(e))then
            summed=real(z%data(destination-1),real32)+real(z%data(e),real32)
            z%data(destination-1)=real(summed,dp);cycle
          end if
        end if
        z%indices(destination)=z%indices(e);z%data(destination)=z%data(e);destination=destination+1
      end do
    end do
    z%indptr(x%n_rows+1)=destination
    z%indices=z%indices(:destination-1);z%data=z%data(:destination-1)
    call ieee_set_status(status)
  end function
  function sparse_leaves(tree,x,features,subsample)result(leaves)
    type(decision_tree_regressor),intent(in)::tree
    type(csr_matrix),intent(in)::x
    integer,intent(in)::features(:)
    logical,intent(in)::subsample
    integer::leaves(x%n_rows),i,node,feature,lo,hi,mid
    real(dp)::value
    logical::go_left
    call require(merge(size(features),x%n_cols,subsample)==tree%n_features_in_, &
      'IsolationForest component query feature count mismatch')
    do i=1,x%n_rows
      node=1
      do while(tree%nodes_(node)%left/=0)
        feature=tree%nodes_(node)%feature
        if(subsample)feature=features(feature)
        value=0;lo=x%indptr(i);hi=x%indptr(i+1)-1
        do while(lo<=hi)
          mid=lo+(hi-lo)/2
          if(x%indices(mid)<feature)then
            lo=mid+1
          else if(x%indices(mid)>feature)then
            hi=mid-1
          else
            value=x%data(mid);exit
          end if
        end do
        ! sklearn Tree._apply_sparse_csr compares directly; unlike dense apply,
        ! NaN goes right even when missing_go_to_left is set on the node.
        go_left=.false.
        if(.not.ieee_is_nan(value).and..not.ieee_is_nan(tree%nodes_(node)%threshold)) &
          go_left=value<=tree%nodes_(node)%threshold
        if(go_left)then
          node=tree%nodes_(node)%left
        else
          node=tree%nodes_(node)%right
        end if
      end do
      leaves(i)=node
    end do
  end function
  function score_samples_csr(self,x)result(scores)
    class(isolation_forest),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows),denominator
    type(csr_matrix)::z
    integer::leaves(x%n_rows),k,i,node
    call require(allocated(self%estimators_),'IsolationForest is not fitted')
    call require(x%n_cols==self%n_features_in_,'IsolationForest query feature count mismatch')
    z=float_sparse(x);scores=0
    do k=1,size(self%estimators_)
      leaves=sparse_leaves(self%estimators_(k),z,self%estimators_features_(k)%values,self%max_features_/=z%n_cols)
      do i=1,size(scores)
        node=leaves(i)
        scores(i)=scores(i)+(real(self%estimators_(k)%nodes_(node)%depth+1,dp)+ &
          path_length(self%estimators_(k)%nodes_(node)%n_samples)-1)
      end do
    end do
    denominator=size(self%estimators_)*path_length(self%max_samples_)
    if(denominator==0)then
      scores=-.5_dp
    else
      scores=-2._dp**(-scores/denominator)
    end if
  end function
  function decision_csr(self,x)result(scores)
    class(isolation_forest),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp)::scores(x%n_rows)
    scores=self%score_samples(x)-self%offset_
  end function
  function predict_csr(self,x)result(labels)
    class(isolation_forest),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer::labels(x%n_rows)
    labels=merge(1,-1,self%decision_function(x)>=0)
  end function
  function isolation_leaves(tree,x)result(leaves)
    type(decision_tree_regressor),intent(in)::tree
    real(dp),intent(in)::x(:,:)
    integer::leaves(size(x,1)),i,node,feature
    logical::go_left
    call require(size(x,2)==tree%n_features_in_,'IsolationForest component query feature count mismatch')
    do i=1,size(x,1)
      node=1
      do while(tree%nodes_(node)%left/=0)
        feature=tree%nodes_(node)%feature;go_left=.false.
        if(ieee_is_nan(x(i,feature)))then
          go_left=tree%nodes_(node)%missing_go_left
        else if(.not.ieee_is_nan(tree%nodes_(node)%threshold))then
          go_left=x(i,feature)<=tree%nodes_(node)%threshold
        end if
        if(go_left)then
          node=tree%nodes_(node)%left
        else
          node=tree%nodes_(node)%right
        end if
      end do
      leaves(i)=node
    end do
  end function
  function float_csc(x)result(z)
    type(csc_matrix),intent(in)::x
    type(csc_matrix)::z
    type(csr_matrix)::view,canonical
    integer::active
    call x%validate()
    call require(x%n_rows>0.and.x%n_cols>0,'IsolationForest CSC features must be nonempty')
    active=x%nnz();view%n_rows=x%n_cols;view%n_cols=x%n_rows
    view%indptr=x%indptr;view%indices=x%indices(:active);view%data=x%data(:active)
    canonical=float_sparse(view);z%n_rows=x%n_rows;z%n_cols=x%n_cols
    call move_alloc(canonical%indptr,z%indptr);call move_alloc(canonical%indices,z%indices);call move_alloc(canonical%data,z%data)
  end function
  function csc_columns(x,columns)result(z)
    type(csc_matrix),intent(in)::x
    integer,intent(in)::columns(:)
    type(csc_matrix)::z
    integer::j,col,first,last,k
    integer(int64)::stored
    call require(all(columns>=1).and.all(columns<=x%n_cols),'IsolationForest selected column out of bounds')
    stored=0
    do j=1,size(columns)
      col=columns(j);stored=stored+x%indptr(col+1)-x%indptr(col)
    end do
    call require(stored<int(huge(1),int64),'IsolationForest selected storage exceeds index range')
    z%n_rows=x%n_rows;z%n_cols=size(columns)
    allocate(z%indptr(z%n_cols+1),z%indices(int(stored)),z%data(int(stored)));z%indptr(1)=1;k=1
    do j=1,size(columns)
      col=columns(j);first=x%indptr(col);last=x%indptr(col+1)-1
      z%indices(k:k+last-first)=x%indices(first:last);z%data(k:k+last-first)=x%data(first:last)
      k=k+last-first+1;z%indptr(j+1)=k
    end do
  end function
  function fit_predict_csr(self,x,sample_weight,random_state)result(labels)
    class(isolation_forest),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    integer::labels(x%n_rows)
    call self%fit(x,sample_weight,random_state);labels=self%predict(x)
  end function
  function fit_predict_csc(self,x,sample_weight,random_state)result(labels)
    class(isolation_forest),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    integer::labels(x%n_rows)
    call self%fit(x,sample_weight,random_state);labels=self%predict(x)
  end function
  function score_samples_csc(self,x)result(values)
    class(isolation_forest),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::values(x%n_rows)
    call require(allocated(self%estimators_),'IsolationForest is not fitted')
    values=self%score_samples(csr_from_csc(x))
  end function
  function decision_csc(self,x)result(values)
    class(isolation_forest),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp)::values(x%n_rows)
    call require(allocated(self%estimators_),'IsolationForest is not fitted')
    values=self%decision_function(csr_from_csc(x))
  end function
  function predict_csc(self,x)result(values)
    class(isolation_forest),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer::values(x%n_rows)
    call require(allocated(self%estimators_),'IsolationForest is not fitted')
    values=self%predict(csr_from_csc(x))
  end function
end module
