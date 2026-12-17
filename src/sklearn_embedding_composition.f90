! sklearn 1.6.1 ensemble/_forest.py, pipeline.py and compose contracts (BSD).
! Typed storage, clone and parameter adapters are original MIT contributions.
module sklearn_embedding_composition
 use sklearn_common,only:dp,require
 use sklearn_tree_embedding,only:random_trees_embedding
 use sklearn_preprocessing,only:one_hot_encoder
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::embedding_supported,embedding_fit_map,embedding_map,embedding_names,reset_embedding,set_embedding_parameter
contains
 logical function embedding_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(random_trees_embedding);ok=.true.
  end select
 end function
 function embedding_fit_map(model,x,names,transform,sample_weight)result(z)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  type(feature_string),optional,intent(in)::names(:)
  logical,intent(in)::transform
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::z
  if(present(names))call require(size(names)==x%n_cols(),'embedding input feature name count mismatch')
  select type(model)
  type is(random_trees_embedding)
   if(allocated(x%dense))then
    call model%fit(x%dense,sample_weight)
   else
    call require(allocated(x%sparse),'embedding input storage is unallocated')
    call model%fit(x%sparse,sample_weight)
   end if
  class default;call require(.false.,'unsupported embedding transformer')
  end select
  if(transform)z=embedding_map(model,x)
 end function
 function embedding_map(model,x)result(z)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  type(composition_matrix)::z
  select type(model)
  type is(random_trees_embedding)
   if(allocated(x%dense))then
    if(model%sparse_output)then
     z%sparse=model%transform_csr(x%dense)
    else
     z%dense=model%transform(x%dense)
    end if
   else
    call require(allocated(x%sparse),'embedding input storage is unallocated')
    if(model%sparse_output)then
     z%sparse=model%transform_csr(x%sparse)
    else
     z%dense=model%transform(x%sparse)
    end if
   end if
  class default;call require(.false.,'unsupported embedding transformer')
  end select
 end function
 function embedding_names(model,input)result(names)
  class(*),intent(in)::model
  type(feature_string),intent(in)::input(:)
  type(feature_string),allocatable::names(:)
  character(64),allocatable::text(:)
  integer::i
  select type(model)
  type is(random_trees_embedding)
   call require(size(input)==model%n_features_in_,'embedding input feature name count mismatch')
   text=model%get_feature_names_out()
  class default;call require(.false.,'unsupported embedding transformer')
  end select
  allocate(names(size(text)))
  do i=1,size(text)
   names(i)%text=trim(text(i))
  end do
 end function
 subroutine reset_embedding(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(random_trees_embedding)
   if(allocated(model%estimators_))deallocate(model%estimators_)
   if(allocated(model%estimator_seeds_))deallocate(model%estimator_seeds_)
   if(allocated(model%node_offsets_))deallocate(model%node_offsets_)
   if(allocated(model%random_target_))deallocate(model%random_target_)
   if(allocated(model%feature_importances_))deallocate(model%feature_importances_)
   model%one_hot_encoder_=one_hot_encoder()
   model%n_features_in_=0;model%n_features_out_=0;model%n_estimators_=0
   model%n_samples_fit_=0;model%n_added_=0;model%n_outputs_=1
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_embedding_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(random_trees_embedding)
   select case(name)
   case('n_estimators');model%n_estimators=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('warm_start');model%warm_start=value%as_logical()
   case('sparse_output');model%sparse_output=value%as_logical()
   case('max_depth')
    model%max_depth=-1
    if(value%kind/=5)model%max_depth=value%as_integer()
   case('max_leaf_nodes')
    model%max_leaf_nodes=0
    if(value%kind/=5)model%max_leaf_nodes=value%as_integer()
   case('min_samples_leaf')
    if(value%kind==1)then
     call model%set_min_samples_leaf(value%as_real())
    else
     call model%set_min_samples_leaf(value%as_integer())
    end if
   case('min_samples_split')
    if(value%kind==1)then
     call model%set_min_samples_split(value%as_real())
    else
     call model%set_min_samples_split(value%as_integer())
    end if
   case('min_weight_fraction_leaf');model%min_weight_fraction_leaf=value%as_real()
   case('min_impurity_decrease');model%min_impurity_decrease=value%as_real()
   case default;handled=.false.
   end select
  class default;handled=.false.
  end select
 end subroutine
end module
