! sklearn IterativeImputer composition contracts; original MIT typed adapters.
module sklearn_iterative_composition
 use sklearn_common,only:dp,require
 use sklearn_iterative_impute,only:iterative_imputer
 use sklearn_feature_extraction,only:feature_string
 use sklearn_feature_storage,only:composition_matrix
 implicit none
 private
 public::iterative_supported,fit_iterative_map,map_iterative_readonly,iterative_feature_names
contains
 logical function iterative_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.false.
  select type(model)
  type is(iterative_imputer);ok=.true.
  end select
 end function
 function name_text(names)result(text)
  type(feature_string),intent(in)::names(:)
  character(:),allocatable::text(:)
  integer::i,width
  width=1
  do i=1,size(names)
   call require(allocated(names(i)%text),'IterativeImputer input name is unallocated')
   width=max(width,len(names(i)%text))
  end do
  allocate(character(width)::text(size(names)))
  do i=1,size(names)
   text(i)=names(i)%text
  end do
 end function
 function fit_iterative_map(model,x,names,transform)result(z)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  type(feature_string),optional,intent(in)::names(:)
  logical,intent(in)::transform
  type(composition_matrix)::z
  character(:),allocatable::text(:)
  call require(allocated(x%dense),'IterativeImputer requires dense input')
  if(present(names))text=name_text(names)
  select type(model)
  type is(iterative_imputer)
   if(transform)then
    z%dense=model%fit_transform(x%dense,text)
   else
    call model%fit(x%dense,text)
   end if
  class default;call require(.false.,'unsupported iterative composition model')
  end select
 end function
 function map_iterative_readonly(model,x)result(z)
  class(*),intent(in)::model
  real(dp),intent(in)::x(:,:)
  real(dp),allocatable::z(:,:)
  select type(model)
  type is(iterative_imputer)
   block
    type(iterative_imputer)::working
    call require(allocated(model%imputation_sequence_),'IterativeImputer is not fitted')
    call require(.not.model%sample_posterior,'posterior IterativeImputer requires mutable composition evaluation')
    working=model;z=working%transform(x)
   end block
  class default;call require(.false.,'unsupported iterative composition model')
  end select
 end function
 function iterative_feature_names(model,input)result(names)
  class(*),intent(in)::model
  type(feature_string),intent(in)::input(:)
  type(feature_string),allocatable::names(:)
  character(:),allocatable::text(:),output(:)
  integer::i
  text=name_text(input)
  select type(model)
  type is(iterative_imputer);output=model%get_feature_names_out(text)
  class default;call require(.false.,'unsupported iterative composition model')
  end select
  allocate(names(size(output)))
  do i=1,size(output)
   names(i)%text=trim(output(i))
  end do
 end function
end module
