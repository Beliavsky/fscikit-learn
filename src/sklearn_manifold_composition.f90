! Fit/fit_transform-only manifold adapters (MIT); sklearn 1.6.1 Pipeline contracts.
! Existing estimator numerics retain their upstream BSD notices.
module sklearn_manifold_composition
 use sklearn_common,only:dp,require
 use sklearn_mds,only:mds
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_parameter_space,only:parameter_value
 implicit none
 private
 public::manifold_fit_supported,fit_manifold_storage,reset_manifold_fit,set_manifold_parameter
contains
 logical function manifold_fit_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(mds);ok=.true.
  end select
 end function
 function fit_manifold_storage(model,x,map,sample_weight)result(z)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  logical,intent(in)::map
  real(dp),optional,intent(in)::sample_weight(:)
  type(composition_matrix)::z
  call require(.not.present(sample_weight),'manifold estimator fit does not accept sample_weight')
  call require(allocated(x%dense),'MDS fitting requires dense input')
  select type(model)
  type is(mds)
   if(map)then
    z%dense=model%fit_transform(x%dense)
   else
    call model%fit(x%dense)
   end if
  class default
   call require(.false.,'unsupported fit-only manifold estimator')
  end select
 end function
 subroutine reset_manifold_fit(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(mds)
   block
    type(mds)::fresh
    fresh%n_components=model%n_components;fresh%n_init=model%n_init
    fresh%max_iter=model%max_iter;fresh%random_state=model%random_state
    fresh%metric=model%metric;fresh%eps=model%eps
    fresh%dissimilarity=model%dissimilarity;fresh%normalized_stress=model%normalized_stress
    model=fresh
   end block
  class default
   handled=.false.
  end select
 end subroutine
 subroutine set_manifold_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  character(:),allocatable::text
  handled=.true.
  select type(model)
  type is(mds)
   select case(name)
   case('n_components');model%n_components=value%as_integer()
   case('n_init');model%n_init=value%as_integer()
   case('max_iter');model%max_iter=value%as_integer()
   case('random_state');model%random_state=value%as_integer()
   case('metric');model%metric=value%as_logical()
   case('eps');model%eps=value%as_real()
   case('dissimilarity')
    text=value%as_text()
    call require(len_trim(text)<=len(model%dissimilarity),'MDS dissimilarity parameter exceeds field width')
    model%dissimilarity=text
   case('normalized_stress')
    if(value%kind==3)then
     model%normalized_stress='false'
     if(value%as_logical())model%normalized_stress='true'
    else
     text=value%as_text();call require(text=='auto','MDS normalized_stress parameter must be logical or auto')
     model%normalized_stress=text
    end if
   case default
    call require(.false.,'unknown MDS parameter: '//name)
   end select
  class default
   handled=.false.
  end select
 end subroutine
end module
