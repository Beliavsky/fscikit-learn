! Dense/CSR/CSC-input RandomTreesEmbedding, adapted from sklearn 1.6.1 ensemble/_forest.py.
! BSD-3-Clause attribution retained in THIRD_PARTY_NOTICES.md.
module sklearn_tree_embedding
  use sklearn_common, only: dp,require
  use sklearn_tree, only: extra_tree_regressor,prepare_tree_training_csc,prepare_tree_queries,check_tree_queries
  use sklearn_tree_features, only: sample_count_control
  use sklearn_sparse, only: csr_matrix
  use sklearn_csc,only:csc_matrix,csc_from_csr,csr_from_csc,csr_active_prefix
  use sklearn_preprocessing, only: one_hot_encoder
  use sklearn_legacy_rng, only: legacy_random_state
  use sklearn_ieee_math, only: ieee_mean,ieee_total,ieee_quotient
  use, intrinsic :: iso_fortran_env, only: real32,int64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite,ieee_is_nan
  implicit none
  private
  public :: random_trees_embedding
  type :: random_trees_embedding
    integer :: n_estimators=100,max_depth=5,min_samples_split=2,min_samples_leaf=1,random_state=0
    integer :: max_leaf_nodes=0
    real(dp) :: min_impurity_decrease=0,min_weight_fraction_leaf=0
    logical :: warm_start=.false.,sparse_output=.true.
    integer :: n_features_in_=0,n_features_out_=0,n_estimators_=0,n_samples_fit_=0,n_added_=0,n_outputs_=1
    type(extra_tree_regressor), allocatable :: estimators_(:)
    type(one_hot_encoder) :: one_hot_encoder_
    integer, allocatable :: estimator_seeds_(:),node_offsets_(:)
    real(dp), allocatable :: random_target_(:),feature_importances_(:)
    type(sample_count_control), private :: leaf_control_,split_control_
  contains
    procedure,private::fit_dense=>embedding_fit,fit_sparse=>embedding_fit_sparse,fit_csc=>embedding_fit_csc
    generic::fit=>fit_dense,fit_sparse,fit_csc
    procedure,private::transform_dense=>embedding_transform,transform_sparse=>embedding_transform_sparse,transform_csc=>embedding_transform_csc
    generic::transform=>transform_dense,transform_sparse,transform_csc
    procedure,private::fit_transform_dense=>embedding_fit_transform,fit_transform_sparse=>embedding_fit_transform_sparse,fit_transform_csc=>embedding_fit_transform_csc
    generic::fit_transform=>fit_transform_dense,fit_transform_sparse,fit_transform_csc
    procedure,private::transform_csr_dense=>embedding_transform_csr,transform_csr_sparse=>embedding_transform_csr_sparse,transform_csr_csc=>embedding_transform_csr_csc
    generic::transform_csr=>transform_csr_dense,transform_csr_sparse,transform_csr_csc
    procedure,private::fit_transform_csr_dense=>embedding_fit_transform_csr,fit_transform_csr_sparse=>embedding_fit_transform_csr_sparse,fit_transform_csr_csc=>embedding_fit_transform_csr_csc
    generic::fit_transform_csr=>fit_transform_csr_dense,fit_transform_csr_sparse,fit_transform_csr_csc
    procedure,private::apply_dense=>embedding_apply,apply_sparse=>embedding_apply_sparse,apply_csc=>embedding_apply_csc
    generic::apply=>apply_dense,apply_sparse,apply_csc
    procedure,private::decision_path_dense=>embedding_path,decision_path_sparse=>embedding_path_sparse,decision_path_csc=>embedding_path_csc
    generic::decision_path=>decision_path_dense,decision_path_sparse,decision_path_csc
    procedure,private::decision_path_csr_dense=>embedding_path_csr,decision_path_csr_sparse=>embedding_path_csr_sparse,decision_path_csr_csc=>embedding_path_csr_csc
    generic::decision_path_csr=>decision_path_csr_dense,decision_path_csr_sparse,decision_path_csr_csc
    procedure :: estimators_samples=>embedding_samples
    procedure :: get_feature_names_out=>embedding_names
    procedure, private :: leaf_integer,leaf_fraction,split_integer,split_fraction
    generic :: set_min_samples_leaf=>leaf_integer,leaf_fraction
    generic :: set_min_samples_split=>split_integer,split_fraction
  end type
contains
  subroutine leaf_integer(self,value)
    class(random_trees_embedding), intent(inout) :: self
    integer, intent(in) :: value
    self%min_samples_leaf=value; call self%leaf_control_%reset()
  end subroutine
  subroutine leaf_fraction(self,value)
    class(random_trees_embedding), intent(inout) :: self
    real(dp), intent(in) :: value
    self%min_samples_leaf=0; call self%leaf_control_%set(value)
  end subroutine
  subroutine split_integer(self,value)
    class(random_trees_embedding), intent(inout) :: self
    integer, intent(in) :: value
    self%min_samples_split=value; call self%split_control_%reset()
  end subroutine
  subroutine split_fraction(self,value)
    class(random_trees_embedding), intent(inout) :: self
    real(dp), intent(in) :: value
    self%min_samples_split=0; call self%split_control_%set(value)
  end subroutine
  subroutine embedding_fit(self,x,sample_weight,random_state)
    class(random_trees_embedding),intent(inout)::self
    real(dp),intent(in)::x(:,:)
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    call embedding_fit_body(self,x,sample_weight,random_state)
  end subroutine
  subroutine embedding_fit_sparse(self,x,sample_weight,random_state)
    class(random_trees_embedding),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp),allocatable::dummy(:,:)
    allocate(dummy(0,x%n_cols))
    call embedding_fit_body(self,dummy,sample_weight,random_state,csr_input=x)
  end subroutine
  subroutine embedding_fit_csc(self,x,sample_weight,random_state)
    class(random_trees_embedding),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp),allocatable::dummy(:,:)
    allocate(dummy(0,x%n_cols))
    call embedding_fit_body(self,dummy,sample_weight,random_state,csc_input=x)
  end subroutine
  subroutine embedding_fit_body(self,x,sample_weight,random_state,csr_input,csc_input)
    class(random_trees_embedding), intent(inout) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in), optional :: sample_weight(:)
    type(csr_matrix),optional,intent(in)::csr_input
    type(csc_matrix),optional,intent(in)::csc_input
    type(csc_matrix)::design
    type(extra_tree_regressor), allocatable :: trees(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(legacy_random_state),target::local_rng
    type(legacy_random_state),pointer::rng
    integer, allocatable :: leaves(:,:)
    real(dp), allocatable :: importances(:,:)
    real(dp) :: total
    integer :: n,p,old,i,j,ignored,count_split,depth,min_leaf,min_split
    n=size(x,1);p=size(x,2)
    if(present(csr_input))then
      n=csr_input%n_rows;p=csr_input%n_cols
    else if(present(csc_input))then
      n=csc_input%n_rows;p=csc_input%n_cols
    end if
    call require(self%n_estimators>0.and.self%n_estimators<huge(1),'invalid tree embedding estimator count')
    if(.not.present(random_state))call require(self%random_state>=0,'tree embedding seed must be nonnegative')
    call require(self%max_depth>=-1,'invalid tree embedding depth')
    min_leaf=self%leaf_control_%resolve(self%min_samples_leaf,n,1,.false.)
    min_split=self%split_control_%resolve(self%min_samples_split,n,2,.true.)
    call require(self%max_leaf_nodes>=0.and.self%max_leaf_nodes/=1,'invalid tree embedding leaf budget')
    call require(ieee_is_finite(self%min_weight_fraction_leaf),'tree embedding weighted leaf fraction must be finite')
    call require(self%min_weight_fraction_leaf>=0.and.self%min_weight_fraction_leaf<=.5_dp, &
      'tree embedding weighted leaf fraction must be in [0,.5]')
    call require(ieee_is_finite(self%min_impurity_decrease),'tree embedding impurity decrease must be finite')
    call require(self%min_impurity_decrease>=0,'tree embedding impurity decrease must be nonnegative')
    ! fit_transform draws targets before Forest.fit validates X and weights.
    if(present(random_state))then
      rng=>random_state
    else
      call local_rng%seed(self%random_state);rng=>local_rng
    end if
    self%random_target_=[(rng%uniform(),i=1,n)]
    if(present(csr_input))then
      design=prepare_tree_training_csc(csc_from_csr(csr_input),n)
    else if(present(csc_input))then
      design=prepare_tree_training_csc(csc_input,n)
    else
    call require(n>0.and.p>0,'tree embedding training features must be nonempty')
    call require(all(ieee_is_finite(x).or.ieee_is_nan(x)),'tree embedding training features contain infinity')
    do j=1,p
      do i=1,n
        if(ieee_is_nan(x(i,j)))cycle
        call require(abs(x(i,j))<=real(huge(0._real32),dp),'tree embedding training features exceed float32 range')
      end do
    end do
    end if
    if(present(sample_weight)) then
      call require(size(sample_weight)==n,'tree embedding weight length mismatch')
      call require(all(ieee_is_finite(sample_weight)),'tree embedding weights must be finite')
    end if
    old=0
    if(self%warm_start.and.allocated(self%estimators_)) then
      old=size(self%estimators_)
      call require(p==self%n_features_in_,'warm tree embedding feature width changed')
      call require(self%n_estimators>=old,'warm tree embedding cannot remove estimators')
    end if
    ! Scalar seeds restart for Forest.fit; borrowed streams continue after y.
    if(.not.present(random_state))call rng%seed(self%random_state)
    ! No-growth warm fits draw targets but skip the seed loop entirely.
    if(self%n_estimators>old)then
      do i=1,old
        ignored=rng%integer_index(2147483647)
      end do
    end if
    allocate(trees(self%n_estimators))
    if(old>0) trees(:old)=self%estimators_
    depth=self%max_depth; if(depth==-1) depth=huge(1)
    do i=old+1,self%n_estimators
      trees(i)%random_state=rng%integer_index(2147483647)-1
      trees(i)%max_depth=depth; trees(i)%max_features=1
      trees(i)%min_samples_leaf=min_leaf; trees(i)%min_samples_split=min_split
      trees(i)%max_leaf_nodes=self%max_leaf_nodes; trees(i)%min_weight_fraction_leaf=self%min_weight_fraction_leaf
      trees(i)%min_impurity_decrease=self%min_impurity_decrease
      if(present(csr_input).or.present(csc_input))then
        call trees(i)%fit(design,self%random_target_,sample_weight)
      else
        call trees(i)%fit(x,self%random_target_,sample_weight)
      end if
    end do
    call move_alloc(trees,self%estimators_)
    self%n_estimators_=size(self%estimators_); self%n_added_=self%n_estimators_-old
    self%n_features_in_=p; self%n_samples_fit_=n
    self%estimator_seeds_=[(self%estimators_(i)%random_state,i=1,self%n_estimators_)]
    if(allocated(self%node_offsets_)) deallocate(self%node_offsets_)
    allocate(self%node_offsets_(self%n_estimators_+1)); self%node_offsets_(1)=0
    do i=1,self%n_estimators_
      call require(self%estimators_(i)%node_count_<=huge(1)-self%node_offsets_(i), &
        'tree embedding node total exceeds integer range')
      self%node_offsets_(i+1)=self%node_offsets_(i)+self%estimators_(i)%node_count_
    end do
    if(present(csr_input))then
      leaves=self%apply(csr_input)
    else if(present(csc_input))then
      leaves=self%apply(csc_input)
    else
      leaves=self%apply(x)
    end if
    self%one_hot_encoder_=one_hot_encoder()
    call self%one_hot_encoder_%fit(real(leaves,dp)); self%n_features_out_=self%one_hot_encoder_%n_features_out_
    count_split=count(self%estimators_%node_count_>1)
    self%feature_importances_=spread(0._dp,1,p)
    if(count_split>0) then
      allocate(importances(count_split,p)); j=0
      do i=1,self%n_estimators_
        if(self%estimators_(i)%node_count_<=1) cycle
        j=j+1; importances(j,:)=self%estimators_(i)%feature_importances_
      end do
      do j=1,p
        self%feature_importances_(j)=ieee_mean(importances(:,j))
      end do
      total=ieee_total(self%feature_importances_)
      do j=1,p
        self%feature_importances_(j)=ieee_quotient(self%feature_importances_(j),total)
      end do
    end if
  end subroutine
  function embedding_apply(self,x) result(leaves)
    class(random_trees_embedding), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable :: leaves(:,:)
    integer :: i
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    call require(size(x,1)>0.and.size(x,2)==self%n_features_in_,'tree embedding query shape mismatch')
    allocate(leaves(size(x,1),size(self%estimators_)))
    do i=1,size(self%estimators_)
      leaves(:,i)=self%estimators_(i)%apply(x)
    end do
  end function
  function embedding_transform(self,x) result(encoded)
    class(random_trees_embedding), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    real(dp), allocatable :: encoded(:,:)
    integer, allocatable :: leaves(:,:)
    leaves=self%apply(x); encoded=self%one_hot_encoder_%transform(real(leaves,dp))
  end function
  function embedding_fit_transform(self,x,sample_weight,random_state) result(encoded)
    class(random_trees_embedding), intent(inout) :: self
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    real(dp), intent(in), optional :: sample_weight(:)
    real(dp), allocatable :: encoded(:,:)
    call self%fit(x,sample_weight,random_state); encoded=self%transform(x)
  end function
  function embedding_transform_csr(self,x) result(encoded)
    class(random_trees_embedding), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    type(csr_matrix) :: encoded
    integer, allocatable :: leaves(:,:)
    leaves=self%apply(x); encoded=self%one_hot_encoder_%transform_csr(real(leaves,dp))
  end function
  function embedding_fit_transform_csr(self,x,sample_weight,random_state) result(encoded)
    class(random_trees_embedding), intent(inout) :: self
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp), intent(in) :: x(:,:)
    real(dp), optional, intent(in) :: sample_weight(:)
    type(csr_matrix) :: encoded
    call self%fit(x,sample_weight,random_state); encoded=self%transform_csr(x)
  end function
  function embedding_path_csr(self,x,n_nodes_ptr) result(indicator)
    class(random_trees_embedding), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, optional, allocatable, intent(out) :: n_nodes_ptr(:)
    type(csr_matrix) :: indicator
    integer, allocatable :: checked(:)
    integer :: i,t,node,pass,position
    integer(int64) :: total
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    call require(size(x,1)>0.and.size(x,2)==self%n_features_in_,'tree embedding query shape mismatch')
    checked=self%estimators_(1)%apply(x) ! Validate NaNs, infinities and float32 range using the tree backend.
    indicator%n_rows=size(x,1); indicator%n_cols=self%node_offsets_(size(self%node_offsets_))
    allocate(indicator%indptr(size(x,1)+1)); indicator%indptr(1)=1
    total=0
    do pass=1,2
      position=1
      do i=1,size(x,1)
        do t=1,size(self%estimators_)
          node=1
          do
            if(pass==1) then
              total=total+1
              call require(total<int(huge(1),int64),'tree embedding sparse path stored count overflow')
            else
              indicator%indices(position)=self%node_offsets_(t)+node; position=position+1
            end if
            if(self%estimators_(t)%nodes_(node)%left==0) exit
            node=path_child(self,t,node,x(i,:))
          end do
        end do
        if(pass==1) indicator%indptr(i+1)=int(total)+1
      end do
      if(pass==1) then
        allocate(indicator%indices(int(total)),indicator%data(int(total))); indicator%data=1
      end if
    end do
    if(present(n_nodes_ptr)) n_nodes_ptr=self%node_offsets_
  end function
  integer function path_child(self,t,node,row) result(child)
    class(random_trees_embedding), intent(in) :: self
    integer, intent(in) :: t,node
    real(dp), intent(in) :: row(:)
    integer :: f
    f=self%estimators_(t)%nodes_(node)%feature
    ! Source decision_path sends NaNs right independently of apply's learned route.
    child=self%estimators_(t)%nodes_(node)%right
    if(ieee_is_nan(row(f)).or.ieee_is_nan(self%estimators_(t)%nodes_(node)%threshold)) return
    if(real(real(row(f),real32),dp)<=self%estimators_(t)%nodes_(node)%threshold) &
      child=self%estimators_(t)%nodes_(node)%left
  end function
  function embedding_path(self,x,n_nodes_ptr) result(indicator)
    class(random_trees_embedding), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer, allocatable, intent(out), optional :: n_nodes_ptr(:)
    integer, allocatable :: indicator(:,:),leaves(:,:)
    integer :: t,i,node
    leaves=self%apply(x) ! Reuse fitted-state, shape and float32-range checks.
    allocate(indicator(size(x,1),self%node_offsets_(size(self%node_offsets_)))); indicator=0
    do t=1,size(self%estimators_)
      do i=1,size(x,1)
        node=1
        do
          indicator(i,self%node_offsets_(t)+node)=1
          if(self%estimators_(t)%nodes_(node)%left==0) exit
          node=path_child(self,t,node,x(i,:))
        end do
      end do
    end do
    if(present(n_nodes_ptr)) n_nodes_ptr=self%node_offsets_
  end function
  function embedding_samples(self) result(samples)
    class(random_trees_embedding), intent(in) :: self
    integer, allocatable :: samples(:,:)
    integer :: i
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    samples=spread([(i,i=1,self%n_samples_fit_)],2,size(self%estimators_))
  end function
  function embedding_names(self,input_features) result(names)
    class(random_trees_embedding), intent(in) :: self
    character(*), intent(in), optional :: input_features(:)
    character(64), allocatable :: names(:)
    integer :: i,j,k,leaf
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    if(present(input_features)) call require(size(input_features)==self%n_features_in_, &
      'tree embedding input feature name count mismatch')
    allocate(names(self%n_features_out_)); k=0
    do i=1,size(self%estimators_)
      do j=1,size(self%one_hot_encoder_%categories_(i)%values)
        k=k+1; leaf=int(self%one_hot_encoder_%categories_(i)%values(j))-1
        write(names(k),'(a,i0,a,i0)') 'randomtreesembedding_',i-1,'_',leaf
      end do
    end do
  end function
  function embedding_transform_sparse(self,x)result(encoded)
    class(random_trees_embedding),intent(in)::self
    type(csr_matrix),intent(in)::x
    real(dp),allocatable::encoded(:,:)
    integer,allocatable::leaves(:,:)
    leaves=self%apply(x);encoded=self%one_hot_encoder_%transform(real(leaves,dp))
  end function
  function embedding_transform_csr_sparse(self,x)result(encoded)
    class(random_trees_embedding),intent(in)::self
    type(csr_matrix),intent(in)::x
    type(csr_matrix)::encoded
    integer,allocatable::leaves(:,:)
    leaves=self%apply(x);encoded=self%one_hot_encoder_%transform_csr(real(leaves,dp))
  end function
  function embedding_fit_transform_sparse(self,x,sample_weight,random_state)result(encoded)
    class(random_trees_embedding),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp),allocatable::encoded(:,:)
    call self%fit(x,sample_weight,random_state)
    encoded=self%transform(x)
  end function
  function embedding_fit_transform_csr_sparse(self,x,sample_weight,random_state)result(encoded)
    class(random_trees_embedding),intent(inout)::self
    type(csr_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(csr_matrix)::encoded
    call self%fit(x,sample_weight,random_state)
    encoded=self%transform_csr(x)
  end function
  function embedding_transform_csc(self,x)result(encoded)
    class(random_trees_embedding),intent(in)::self
    type(csc_matrix),intent(in)::x
    real(dp),allocatable::encoded(:,:)
    integer,allocatable::leaves(:,:)
    leaves=self%apply(x);encoded=self%one_hot_encoder_%transform(real(leaves,dp))
  end function
  function embedding_transform_csr_csc(self,x)result(encoded)
    class(random_trees_embedding),intent(in)::self
    type(csc_matrix),intent(in)::x
    type(csr_matrix)::encoded
    integer,allocatable::leaves(:,:)
    leaves=self%apply(x);encoded=self%one_hot_encoder_%transform_csr(real(leaves,dp))
  end function
  function embedding_fit_transform_csc(self,x,sample_weight,random_state)result(encoded)
    class(random_trees_embedding),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    real(dp),allocatable::encoded(:,:)
    call self%fit(x,sample_weight,random_state)
    encoded=self%transform(x)
  end function
  function embedding_fit_transform_csr_csc(self,x,sample_weight,random_state)result(encoded)
    class(random_trees_embedding),intent(inout)::self
    type(csc_matrix),intent(in)::x
    real(dp),optional,intent(in)::sample_weight(:)
    type(legacy_random_state),optional,target,intent(inout)::random_state
    type(csr_matrix)::encoded
    call self%fit(x,sample_weight,random_state)
    encoded=self%transform_csr(x)
  end function
  function embedding_apply_sparse(self,x)result(leaves)
    class(random_trees_embedding),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable::leaves(:,:)
    type(csr_matrix)::query
    integer::t
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    query=prepare_tree_queries(csr_active_prefix(x))
    call check_tree_queries(self%estimators_(1),query)
    allocate(leaves(x%n_rows,size(self%estimators_)))
    do t=1,size(self%estimators_)
      leaves(:,t)=self%estimators_(t)%apply(query,check_input=.false.)
    end do
  end function
  function embedding_apply_csc(self,x)result(leaves)
    class(random_trees_embedding),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable::leaves(:,:)
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    leaves=self%apply(csr_from_csc(x))
  end function
  function embedding_path_csr_sparse(self,x,n_nodes_ptr)result(indicator)
    class(random_trees_embedding),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable,optional,intent(out)::n_nodes_ptr(:)
    type(csr_matrix)::indicator,query
    type(csr_matrix),allocatable::parts(:)
    integer::t,i,j,k
    integer(int64)::stored
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    query=prepare_tree_queries(csr_active_prefix(x))
    call check_tree_queries(self%estimators_(1),query)
    allocate(parts(size(self%estimators_)));stored=0
    do t=1,size(parts)
      parts(t)=self%estimators_(t)%decision_path(query,check_input=.false.)
      stored=stored+size(parts(t)%data,kind=int64)
      call require(stored<int(huge(1),int64),'tree embedding sparse path stored count overflow')
    end do
    indicator%n_rows=x%n_rows;indicator%n_cols=self%node_offsets_(size(self%node_offsets_))
    allocate(indicator%indptr(x%n_rows+1),indicator%indices(int(stored)),indicator%data(int(stored)))
    indicator%indptr(1)=1;indicator%data=1;k=1
    do i=1,x%n_rows
      do t=1,size(parts)
        do j=parts(t)%indptr(i),parts(t)%indptr(i+1)-1
          indicator%indices(k)=self%node_offsets_(t)+parts(t)%indices(j);k=k+1
        end do
      end do
      indicator%indptr(i+1)=k
    end do
    if(present(n_nodes_ptr))n_nodes_ptr=self%node_offsets_
    call indicator%validate()
  end function
  function embedding_path_csr_csc(self,x,n_nodes_ptr)result(indicator)
    class(random_trees_embedding),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable,optional,intent(out)::n_nodes_ptr(:)
    type(csr_matrix)::indicator
    call require(allocated(self%estimators_),'tree embedding is not fitted')
    indicator=self%decision_path_csr(csr_from_csc(x),n_nodes_ptr)
  end function
  function embedding_path_sparse(self,x,n_nodes_ptr)result(indicator)
    class(random_trees_embedding),intent(in)::self
    type(csr_matrix),intent(in)::x
    integer,allocatable,optional,intent(out)::n_nodes_ptr(:)
    integer,allocatable::indicator(:,:)
    type(csr_matrix)::path
    integer::i,k
    path=self%decision_path_csr(x,n_nodes_ptr)
    allocate(indicator(path%n_rows,path%n_cols));indicator=0
    do i=1,path%n_rows
      do k=path%indptr(i),path%indptr(i+1)-1
        indicator(i,path%indices(k))=1
      end do
    end do
  end function
  function embedding_path_csc(self,x,n_nodes_ptr)result(indicator)
    class(random_trees_embedding),intent(in)::self
    type(csc_matrix),intent(in)::x
    integer,allocatable,optional,intent(out)::n_nodes_ptr(:)
    integer,allocatable::indicator(:,:)
    type(csr_matrix)::path
    integer::i,k
    path=self%decision_path_csr(x,n_nodes_ptr)
    allocate(indicator(path%n_rows,path%n_cols));indicator=0
    do i=1,path%n_rows
      do k=path%indptr(i),path%indptr(i+1)-1
        indicator(i,path%indices(k))=1
      end do
    end do
  end function
end module
